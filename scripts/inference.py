import os
import cv2
import math
import copy
import torch
import glob
import shutil
import pickle
import argparse
import numpy as np
import subprocess
from tqdm import tqdm
from omegaconf import OmegaConf
from transformers import WhisperModel
import sys

from musetalk.utils.blending import get_image, get_image_blending, get_image_prepare_material
from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.utils import get_file_type, get_video_fps, datagen, load_all_model


def v15_crop_box(bbox, margin, frame_shape):
    """Return a SQUARE crop box for v15.

    Upstream expands only y2 by --extra_margin, so a 270x270 bbox becomes
    270x280 and is then resized to 256x256 -- a 3.7% vertical squash that
    flattens the lips. Keep the box square, shift it down by half the margin
    (to include more chin), and slide it inside the frame instead of clamping
    (clamping would break squareness again).
    """
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    side = max(x2 - x1, y2 - y1) + max(0, int(margin))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0 + int(margin) / 2.0
    nx1 = int(round(cx - side / 2.0)); nx2 = nx1 + side
    ny1 = int(round(cy - side / 2.0)); ny2 = ny1 + side
    H, W = frame_shape[:2]
    if nx1 < 0:
        nx2 -= nx1; nx1 = 0
    if ny1 < 0:
        ny2 -= ny1; ny1 = 0
    if nx2 > W:
        nx1 -= (nx2 - W); nx2 = W
    if ny2 > H:
        ny1 -= (ny2 - H); ny2 = H
    return max(0, nx1), max(0, ny1), min(W, nx2), min(H, ny2)
from musetalk.utils.preprocessing import get_landmark_and_bbox, read_imgs, coord_placeholder

def fast_check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except:
        return False

@torch.no_grad()
def main(args):
    # Configure ffmpeg path
    if not fast_check_ffmpeg():
        print("Adding ffmpeg to PATH")
        # Choose path separator based on operating system
        path_separator = ';' if sys.platform == 'win32' else ':'
        os.environ["PATH"] = f"{args.ffmpeg_path}{path_separator}{os.environ['PATH']}"
        if not fast_check_ffmpeg():
            print("Warning: Unable to find ffmpeg, please ensure ffmpeg is properly installed")
    
    # Set computing device
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    # Load model weights
    vae, unet, pe = load_all_model(
        unet_model_path=args.unet_model_path, 
        vae_type=args.vae_type,
        unet_config=args.unet_config,
        device=device
    )
    timesteps = torch.tensor([0], device=device)

    # Convert models to half precision if float16 is enabled
    if args.unet_fp32:
        # GTX 16xx (Turing) has fp16 throughput capped at 1/64 and this UNet
        # overflows in fp16 anyway (all-NaN latents -> white blobs). fp32 is
        # both numerically exact AND ~2.5x faster here (0.79s/frame vs 1.95).
        # VAE stays fp16 in memory but runs encode/decode in fp32; Whisper stays
        # fp16 to save VRAM, its features are upcast before the UNet.
        print("[precision] UNet fp32 (exact + fastest on Turing); VAE fp32; Whisper fp16")
        # With --stage_offload only one model is resident at a time, so the VAE
        # can afford fp32 (0.14s/frame) instead of bf16 (0.31s/frame).
        vae.vae = vae.vae.float()
        vae._force_fp32 = True
    elif args.unet_bf16:
        # bfloat16: same 2-byte footprint as fp16 but an 8-bit exponent, so it
        # does not overflow on Turing. PyTorch emulates it on GTX 16xx (slower,
        # but numerically correct) -- this is the viable option on 6GB cards
        # where a full fp32 UNet does not fit.
        print("[precision] UNet/PE/Whisper in bfloat16, VAE encode+decode in float32")
        pe = pe.to(torch.bfloat16)
        unet.model = unet.model.to(torch.bfloat16)
        vae.vae = vae.vae.half()
        vae._force_fp32 = True
    elif args.use_float16:
        pe = pe.half()
        # VAE weights stay in fp16 (VRAM budget on 6GB cards), but --vae_fp32
        # makes encode/decode upcast to fp32. This fixes NaN latents on Turing
        # GPUs without paying the full fp32-VAE memory cost.
        vae.vae = vae.vae.half()
        if args.vae_fp32:
            vae._force_fp32 = True
            print("[precision] VAE encode/decode forced to float32 (weights kept fp16)")
        unet.model = unet.model.half()
    
    # Move models to specified device
    pe = pe.to(device)
    vae.vae = vae.vae.to(device)
    unet.model = unet.model.to(device)
        
    # Initialize audio processor and Whisper model
    audio_processor = AudioProcessor(feature_extractor_path=args.whisper_dir)
    # Keep Whisper in fp16 even when the UNet runs fp32: it saves ~300MB VRAM
    # and its features are upcast to the UNet dtype right before the forward.
    weight_dtype = torch.float16 if args.unet_fp32 else unet.model.dtype
    whisper = WhisperModel.from_pretrained(args.whisper_dir)
    whisper = whisper.to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)
    
    # Initialize face parser with configurable parameters based on version
    if args.version == "v15":
        fp = FaceParsing(
            left_cheek_width=args.left_cheek_width,
            right_cheek_width=args.right_cheek_width
        )
    else:  # v1
        fp = FaceParsing()
    
    # Load inference configuration
    inference_config = OmegaConf.load(args.inference_config)
    print("Loaded inference config:", inference_config)
    
    # Process each task
    for task_id in inference_config:
        try:
            # Get task configuration
            video_path = inference_config[task_id]["video_path"]
            audio_path = inference_config[task_id]["audio_path"]
            if "result_name" in inference_config[task_id]:
                args.output_vid_name = inference_config[task_id]["result_name"]
            
            # Set bbox_shift based on version
            if args.version == "v15":
                bbox_shift = 0  # v15 uses fixed bbox_shift
            else:
                bbox_shift = inference_config[task_id].get("bbox_shift", args.bbox_shift)  # v1 uses config or default
            
            # Set output paths
            input_basename = os.path.basename(video_path).split('.')[0]
            audio_basename = os.path.basename(audio_path).split('.')[0]
            output_basename = f"{input_basename}_{audio_basename}"
            
            # Create temporary directories
            temp_dir = os.path.join(args.result_dir, f"{args.version}")
            os.makedirs(temp_dir, exist_ok=True)
            
            # Set result save paths
            result_img_save_path = os.path.join(temp_dir, output_basename)
            crop_coord_save_path = os.path.join(args.result_dir, "../", input_basename+".pkl")
            os.makedirs(result_img_save_path, exist_ok=True)
            
            # Set output video paths
            if args.output_vid_name is None:
                output_vid_name = os.path.join(temp_dir, output_basename + ".mp4")
            else:
                output_vid_name = os.path.join(temp_dir, args.output_vid_name)
            output_vid_name_concat = os.path.join(temp_dir, output_basename + "_concat.mp4")
            
            # Extract frames from source video
            if get_file_type(video_path) == "video":
                save_dir_full = os.path.join(temp_dir, input_basename)
                os.makedirs(save_dir_full, exist_ok=True)
                cmd = f"ffmpeg -v fatal -i {video_path} -start_number 0 {save_dir_full}/%08d.png"
                os.system(cmd)
                input_img_list = sorted(glob.glob(os.path.join(save_dir_full, '*.[jpJP][pnPN]*[gG]')))
                fps = get_video_fps(video_path)
            elif get_file_type(video_path) == "image":
                input_img_list = [video_path]
                fps = args.fps
            elif os.path.isdir(video_path):
                input_img_list = glob.glob(os.path.join(video_path, '*.[jpJP][pnPN]*[gG]'))
                input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                fps = args.fps
            else:
                raise ValueError(f"{video_path} should be a video file, an image file or a directory of images")

            # Extract audio features
            whisper_input_features, librosa_length = audio_processor.get_audio_feature(audio_path)
            whisper_chunks = audio_processor.get_whisper_chunk(
                whisper_input_features, 
                device, 
                weight_dtype, 
                whisper, 
                librosa_length,
                fps=fps,
                audio_padding_length_left=args.audio_padding_length_left,
                audio_padding_length_right=args.audio_padding_length_right,
            )
            
            # Preprocess input images
            if os.path.exists(crop_coord_save_path) and args.use_saved_coord:
                print("Using saved coordinates")
                with open(crop_coord_save_path, 'rb') as f:
                    coord_list = pickle.load(f)
                frame_list = read_imgs(input_img_list)
            else:
                print("Extracting landmarks... time-consuming operation")
                coord_list, frame_list = get_landmark_and_bbox(input_img_list, bbox_shift)
                with open(crop_coord_save_path, 'wb') as f:
                    pickle.dump(coord_list, f)
            
            print(f"Number of frames: {len(frame_list)}")         
            
            # Process each frame
            # Park the UNet on CPU while the VAE encodes: on a 6GB card both
            # models resident pushes the peak past the VRAM limit and Windows
            # starts paging to shared memory, which is ~5x slower.
            _offload = args.stage_offload and torch.cuda.is_available()
            if _offload:
                unet.model.to("cpu")
                torch.cuda.empty_cache()
                print("[offload] UNet parked on CPU while VAE encodes frames")

            input_latent_list = []
            for bbox, frame in zip(coord_list, frame_list):
                if bbox == coord_placeholder:
                    continue
                if args.version == "v15":
                    x1, y1, x2, y2 = v15_crop_box(bbox, args.extra_margin, frame.shape)
                else:
                    x1, y1, x2, y2 = bbox
                crop_frame = frame[y1:y2, x1:x2]
                crop_frame = cv2.resize(crop_frame, (256,256), interpolation=cv2.INTER_LANCZOS4)
                latents = vae.get_latents_for_unet(crop_frame)
                input_latent_list.append(latents)

            if _offload:
                vae.vae.to("cpu")
                torch.cuda.empty_cache()
                unet.model.to(device)
                print("[offload] VAE parked on CPU while UNet runs")
        
            # Smooth first and last frames
            frame_list_cycle = frame_list + frame_list[::-1]
            coord_list_cycle = coord_list + coord_list[::-1]
            input_latent_list_cycle = input_latent_list + input_latent_list[::-1]
            
            # Batch inference
            print("Starting inference")
            video_num = len(whisper_chunks)
            batch_size = args.batch_size
            gen = datagen(
                whisper_chunks=whisper_chunks,
                vae_encode_latents=input_latent_list_cycle,
                batch_size=batch_size,
                delay_frame=0,
                device=device,
            )
            
            res_latent_list = []
            total = int(np.ceil(float(video_num) / batch_size))
            
            # Execute inference
            for i, (whisper_batch, latent_batch) in enumerate(tqdm(gen, total=total)):
                audio_feature_batch = pe(whisper_batch).to(dtype=unet.model.dtype)
                latent_batch = latent_batch.to(dtype=unet.model.dtype)
                
                pred_latents = unet.model(latent_batch, timesteps, encoder_hidden_states=audio_feature_batch).sample
                if os.environ.get("MT_DEBUG"):
                    print(
                        f"[dbg] batch {i}: in_latents |max|={latent_batch.abs().max().item():.3f} "
                        f"in_nan={int(torch.isnan(latent_batch).sum())} | "
                        f"out |max|={pred_latents.abs().max().item():.3f} "
                        f"out_nan={int(torch.isnan(pred_latents).sum())} "
                        f"out_inf={int(torch.isinf(pred_latents).sum())} | "
                        f"audio|max|={audio_feature_batch.abs().max().item():.3f} "
                        f"audio_nan={int(torch.isnan(audio_feature_batch).sum())}",
                        flush=True,
                    )
                # fp16 UNet can blow up on Turing GPUs; clamp keeps decode finite
                if os.environ.get("MT_CLAMP"):
                    pred_latents = torch.clamp(pred_latents, -20.0, 20.0)
                # Defer decoding: keeping only latents means the VAE does not
                # have to be resident while the UNet runs.
                res_latent_list.append(pred_latents.detach())

            # Decode all latents in one pass, after the UNet has been released.
            if _offload:
                unet.model.to("cpu")
                torch.cuda.empty_cache()
                vae.vae.to(device)
                print("[offload] UNet released; decoding latents with VAE")

            print("Decoding generated latents")
            res_frame_list = []
            all_latents = torch.cat(res_latent_list, dim=0)
            _dec_batch = 8
            for _s in range(0, all_latents.shape[0], _dec_batch):
                _chunk = all_latents[_s:_s + _dec_batch].to(device)
                res_frame_list.extend(vae.decode_latents(_chunk))
            
            # Pad generated images to original video size
            print("Padding generated images to original video size")
            # The body mask (face parsing) depends only on the *source* frame and
            # the fixed bbox, and source frames are cycled. On a 298s narration
            # driven by an 8s clip that means the same 192 masks get recomputed
            # ~37 times each. Cache them by cycle index.
            mask_cache = {}
            # Source-frame VAE round-trip cache, keyed by cycle index. The
            # residual (source - VAE(source)) is what step 2 below adds back,
            # and it only depends on the source frame, so 192 encodes cover a
            # 298s narration with 37x reuse.
            _vae_rt_cache = {}
            for i, res_frame in enumerate(tqdm(res_frame_list)):
                bbox = coord_list_cycle[i%(len(coord_list_cycle))]
                ori_frame = copy.deepcopy(frame_list_cycle[i%(len(frame_list_cycle))])
                x1, y1, x2, y2 = bbox
                if args.version == "v15":
                    x1, y1, x2, y2 = v15_crop_box(bbox, args.extra_margin, ori_frame.shape)
                try:
                    if i == 30:
                        cv2.imwrite(os.path.join(args.result_dir, "debug_res_frame_30.png"),
                                    cv2.resize(res_frame.astype(np.uint8), (256, 256)))
                        cv2.imwrite(os.path.join(args.result_dir, "debug_ori_frame_30.png"), ori_frame)
                        print(f"[debug] dumped res_frame & ori_frame at i={i}, bbox={bbox}")
                    # VAE decode always softens high frequencies (8x spatial
                    # compression). Re-sharpen in the 256x256 domain BEFORE
                    # upscaling, then upscale with LANCZOS4 instead of the
                    # default bilinear -- bilinear on a 256->270 scale is the
                    # second biggest contributor to a mushy mouth.
                    _rf = res_frame.astype(np.float32)
                    _oc = cv2.resize(ori_frame[y1:y2, x1:x2], (256, 256),
                                     interpolation=cv2.INTER_LANCZOS4).astype(np.float32)

                    # ---- (1) base sharpening ----
                    _amt = float(os.environ.get("MT_SHARPEN", "0.6"))
                    if _amt > 0:
                        _r_lo = cv2.GaussianBlur(_rf, (0, 0), 1.2)
                        _rf = _rf + (_rf - _r_lo) * _amt

                    # ---- (2) VAE round-trip residual, full band ----
                    # R = source - VAE(source) is EXACTLY the band that the
                    # SD-VAE's 8x spatial compression destroys. Adding R to the
                    # generated frame therefore gives the new mouth the same
                    # texture spectrum as the original footage, instead of the
                    # VAE's own smooth reconstruction. Unlike a high-pass taken
                    # straight off the source, R carries no low frequency at
                    # all -- no mouth shape, no lip line -- so it cannot ghost
                    # the closed mouth onto the new one, which is why it can be
                    # applied at full strength (MT_VAE_RES=1.0) rather than the
                    # timid 0.55 of the old band-pass.
                    _vres = float(os.environ.get("MT_VAE_RES", "1.0"))
                    if _vres > 0:
                        _cyc_i = i % len(frame_list_cycle)
                        if _cyc_i in _vae_rt_cache:
                            _ov = _vae_rt_cache[_cyc_i]
                        else:
                            try:
                                _t = np.ascontiguousarray(_oc[..., ::-1])
                                _t = torch.from_numpy(_t).to(device)
                                _t = _t.permute(2, 0, 1).unsqueeze(0).float().div(127.5).sub(1.0)
                                with torch.no_grad():
                                    _ov = vae.decode_latents(vae.encode_latents(_t))[0]
                                _ov = _ov.astype(np.float32)
                                if _ov.shape[:2] != (256, 256):
                                    _ov = cv2.resize(_ov, (256, 256))
                            except Exception as _e:
                                print(f"[vae-res] roundtrip failed at cyc {_cyc_i}: {_e}")
                                _ov = _oc
                            _vae_rt_cache[_cyc_i] = _ov
                        # Where the generated frame already matches the source
                        # (cheeks, chin, lip corners) trust R fully. Where it
                        # differs a lot (open mouth) dial it down, since the
                        # source's residual there belongs to a different shape.
                        _diff = np.abs(_rf - _oc).mean(axis=2)
                        _tol = float(os.environ.get("MT_VAE_TOL", "45"))
                        _w = np.clip(1.0 - _diff / _tol, 0.0, 1.0)
                        _w = cv2.GaussianBlur(_w, (0, 0), 4.0)[..., None]
                        # A full-band R also drags back the source's H.264
                        # blocking noise (<1px), which reads as gritty sand on
                        # the skin. Low-pass just the residue by ~0.8px: every
                        # real pore and lip crease survives, the codec mush does
                        # not. Override with MT_VAE_DENOISE.
                        _res = _oc - _ov
                        _dn = float(os.environ.get("MT_VAE_DENOISE", "0.8"))
                        if _dn > 0:
                            _res = cv2.GaussianBlur(_res, (0, 0), _dn)
                        _rf = _rf + _res * (_vres * _w)

                    # ---- (3) mid-band transfer (carried over from v5) ----
                    # R above is band-limited by what the VAE throws away, which
                    # is mostly <3px. The 3-8px band (lip creases, specular
                    # ridges) survives the VAE but is blurred away by the UNet
                    # itself, so it still needs lifting -- and this is the step
                    # that measured 101% of source sharpness on the upper lip
                    # in v5. Keep it, but at a lower weight now that R already
                    # covers the fine end.
                    _dk = float(os.environ.get("MT_DETAIL", "0.55"))
                    if _dk > 0:
                        _dsig = float(os.environ.get("MT_DETAIL_SIGMA", "3.2"))
                        _dlo = float(os.environ.get("MT_DETAIL_LO", "1.1"))
                        _detail = (cv2.GaussianBlur(_oc, (0, 0), _dlo)
                                   - cv2.GaussianBlur(_oc, (0, 0), _dsig))
                        _ddiff = np.abs(_rf - _oc).mean(axis=2)
                        _dwgt = np.clip(1.0 - _ddiff / float(os.environ.get("MT_DETAIL_TOL", "34")), 0.0, 1.0)
                        _dwgt = cv2.GaussianBlur(_dwgt, (0, 0), 8.0)[..., None]
                        _rf = _rf + _detail * (_dk * _dwgt)

                    # ---- (4) texture energy transfer ----
                    # R cannot help on the open mouth (different shape), so
                    # there the fix is energy, not content: rescale the
                    # generated high-frequency band to the local energy of the
                    # source. Structure stays the model's, only the "bite" of
                    # the detail is matched, so no double edges appear.
                    _tg = float(os.environ.get("MT_TEX_GAIN", "1.0"))
                    if _tg > 0:
                        _tsig = float(os.environ.get("MT_TEX_SIGMA", "1.5"))
                        _b_s = _oc - cv2.GaussianBlur(_oc, (0, 0), _tsig)
                        _b_r = _rf - cv2.GaussianBlur(_rf, (0, 0), _tsig)
                        _e_s = np.sqrt(cv2.GaussianBlur((_b_s * _b_s).mean(axis=2), (0, 0), 4.0))
                        _e_r = np.sqrt(cv2.GaussianBlur((_b_r * _b_r).mean(axis=2), (0, 0), 4.0))
                        _gain = np.clip((_e_s + 2.0) / (_e_r + 2.0), 0.8, 2.6)
                        _gain = 1.0 + (_gain - 1.0) * _tg
                        _rf = cv2.GaussianBlur(_rf, (0, 0), _tsig) + _b_r * _gain[..., None]

                    _rf = np.clip(_rf, 0, 255).astype(np.uint8)
                    res_frame = cv2.resize(_rf, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LANCZOS4)
                except:
                    continue
                
                # Merge results with version-specific parameters
                if args.version == "v15":
                    _cyc = i % len(frame_list_cycle)
                    if _cyc not in mask_cache:
                        mask_cache[_cyc] = get_image_prepare_material(
                            ori_frame, [x1, y1, x2, y2], fp=fp, mode=args.parsing_mode
                        )
                    _mask, _crop = mask_cache[_cyc]
                    combine_frame = get_image_blending(ori_frame, res_frame, [x1, y1, x2, y2], _mask, _crop)
                else:
                    combine_frame = get_image(ori_frame, res_frame, [x1, y1, x2, y2], fp=fp)
                cv2.imwrite(f"{result_img_save_path}/{str(i).zfill(8)}.png", combine_frame)

            # Save prediction results
            temp_vid_path = f"{temp_dir}/temp_{input_basename}_{audio_basename}.mp4"
            # MuseTalk drives the mouth from a centred Whisper window, so the
            # synthesised mouth runs ~5 frames AHEAD of the audio track on this
            # pipeline (measured by correlating mouth-openness against the audio
            # envelope: peak at +5 frames, i.e. ~208ms at 24fps). Anything above
            # ~100ms is plainly visible as "the lips move before the sound".
            # Pad the head with a cloned first frame to shift the picture back.
            _delay_ms = float(os.environ.get("MT_LIP_DELAY_MS", "208"))
            if _delay_ms > 0:
                _vf = (f"tpad=start_duration={_delay_ms/1000.0:.4f}:start_mode=clone,"
                       f"setpts=PTS-STARTPTS,fps={fps},format=yuv420p")
            else:
                _vf = "format=yuv420p"
            # crf 18 is a delivery-quality default, but here the *upper* face is
            # never regenerated and still came out at 79% of the source's
            # Laplacian energy -- i.e. most of the softness was encoding, not
            # the model. crf 10 + veryslow keeps it visually lossless.
            _crf = os.environ.get("MT_CRF", "10")
            _preset = os.environ.get("MT_PRESET", "veryslow")
            cmd_img2video = (f'ffmpeg -y -v warning -r {fps} -f image2 -i "{result_img_save_path}/%08d.png" '
                             f'-vcodec libx264 -vf "{_vf}" -crf {_crf} -preset {_preset} "{temp_vid_path}"')
            print("Video generation command:", cmd_img2video)
            os.system(cmd_img2video)

            cmd_combine_audio = (f'ffmpeg -y -v warning -i "{audio_path}" -i "{temp_vid_path}" '
                                 f'-c:v copy -c:a aac -b:a 192k -shortest "{output_vid_name}"')
            print("Audio combination command:", cmd_combine_audio)
            os.system(cmd_combine_audio)
            
            # Clean up temporary files
            shutil.rmtree(result_img_save_path)
            os.remove(temp_vid_path)
            
            shutil.rmtree(save_dir_full)
            if not args.saved_coord:
                os.remove(crop_coord_save_path)
                    
            print(f"Results saved to {output_vid_name}")
        except Exception as e:
            print("Error occurred during processing:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffmpeg_path", type=str, default="./ffmpeg-4.4-amd64-static/", help="Path to ffmpeg executable")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--vae_type", type=str, default="sd-vae", help="Type of VAE model")
    parser.add_argument("--unet_config", type=str, default="./models/musetalk/config.json", help="Path to UNet configuration file")
    parser.add_argument("--unet_model_path", type=str, default="./models/musetalkV15/unet.pth", help="Path to UNet model weights")
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper", help="Directory containing Whisper model")
    parser.add_argument("--inference_config", type=str, default="configs/inference/test_img.yaml", help="Path to inference configuration file")
    parser.add_argument("--bbox_shift", type=int, default=0, help="Bounding box shift value")
    parser.add_argument("--result_dir", default='./results', help="Directory for output results")
    parser.add_argument("--extra_margin", type=int, default=10, help="Extra margin for face cropping")
    parser.add_argument("--fps", type=int, default=25, help="Video frames per second")
    parser.add_argument("--audio_padding_length_left", type=int, default=2, help="Left padding length for audio")
    parser.add_argument("--audio_padding_length_right", type=int, default=2, help="Right padding length for audio")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    parser.add_argument("--output_vid_name", type=str, default=None, help="Name of output video file")
    parser.add_argument("--use_saved_coord", action="store_true", help='Use saved coordinates to save time')
    parser.add_argument("--saved_coord", action="store_true", help='Save coordinates for future use')
    parser.add_argument("--use_float16", action="store_true", help="Use float16 for faster inference")
    parser.add_argument("--unet_bf16", action="store_true", help="Run UNet in bfloat16 (avoids fp16 overflow/NaN on Turing GPUs; VAE stays fp32)")
    parser.add_argument("--unet_fp32", action="store_true", help="Run UNet in float32 -- exact and actually fastest on GTX 16xx (recommended)")
    parser.add_argument("--stage_offload", action="store_true", help="Keep only one model on GPU at a time (VAE vs UNet) so 6GB cards stop paging to shared memory")
    parser.add_argument("--vae_fp32", action="store_true", help="Keep VAE in float32 while UNet runs in float16 (fixes black-blob artifacts on Turing/GTX16xx GPUs)")
    parser.add_argument("--parsing_mode", default='jaw', help="Face blending parsing mode")
    parser.add_argument("--left_cheek_width", type=int, default=90, help="Width of left cheek region")
    parser.add_argument("--right_cheek_width", type=int, default=90, help="Width of right cheek region")
    parser.add_argument("--version", type=str, default="v15", choices=["v1", "v15"], help="Model version to use")
    args = parser.parse_args()
    main(args)
