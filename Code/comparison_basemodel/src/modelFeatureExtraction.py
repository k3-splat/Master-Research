import os
import torch
import librosa
import numpy as np
from transformers import AutoFeatureExtractor, AutoModel, AutoModelForCTC

# ==========================================
# 設定
# ==========================================
AUDIO_PATH = "podcast_audio.wav"       # Podcast音声ファイルのパス
OUTPUT_DIR = "./extracted_features"    # 特徴量の保存先
SAMPLE_RATE = 16000                    # モデルが期待するサンプリングレート (16kHz)
CHUNK_SEC = 30.0                       # 1回に入力するチャンク長 (秒)
OVERLAP_SEC = 2.0                      # チャンク境界の文脈途切れを防ぐオーバーラップ (秒)

# 比較するベースラインモデル一覧
BASELINE_MODELS = {
    "wav2vec2_base": ("facebook/wav2vec2-base", False),
    "hubert_base": ("facebook/hubert-base-ls960", False),
    "wavlm_base_plus": ("microsoft/wavlm-base-plus", False),
    "hubert_phoneme_en": ("Peacockery/hubert-base-phoneme-en", True),  # CTC出力も確認したい場合はTrue
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """音声をモノラル・16kHzで読み込む"""
    wav, _ = librosa.load(path, sr=target_sr, mono=True)
    return wav


def extract_hidden_states_chunked(
    model,
    feature_extractor,
    wav: np.ndarray,
    sr: int = 16000,
    chunk_sec: float = 30.0,
    overlap_sec: float = 2.0,
    is_ctc: bool = False,
):
    """
    長尺音声をチャンク分割して全隠れ層 (hidden_states) を抽出し、
    時系列に沿って連結する。
    """
    chunk_samples = int(chunk_sec * sr)
    overlap_samples = int(overlap_sec * sr)
    step_samples = chunk_samples - 2 * overlap_samples

    # モデルのフレームレートは50Hz (20ms/frame = 320 samples/frame @ 16kHz)
    samples_per_frame = sr // 50
    overlap_frames = overlap_samples // samples_per_frame

    total_samples = len(wav)
    layer_buffers = None

    model.eval()
    with torch.no_grad():
        start = 0
        chunk_idx = 0
        while start < total_samples:
            end = min(start + chunk_samples, total_samples)
            chunk = wav[start:end]

            # 極端に短い末尾チャンクはパディングしてスキップせず処理
            if len(chunk) < samples_per_frame * 2:
                break

            inputs = feature_extractor(
                chunk,
                sampling_rate=sr,
                return_tensors="pt",
                padding=False,
            )
            input_values = inputs["input_values"].to(device)

            # 推論（output_hidden_states=True で全層の出力を取得）
            outputs = model(input_values, output_hidden_states=True)
            hidden_states = outputs.hidden_states  # tuple of (1, T, D)

            num_layers = len(hidden_states)
            if layer_buffers is None:
                layer_buffers = [[] for _ in range(num_layers)]

            # チャンクの前後オーバーラップ部分をトリミングして連結
            for l_idx, hs in enumerate(hidden_states):
                hs_np = hs.squeeze(0).cpu().numpy()  # (T, D)
                t_len = hs_np.shape[0]

                trim_left = overlap_frames if start > 0 else 0
                trim_right = overlap_frames if end < total_samples else 0

                if trim_right > 0:
                    hs_trimmed = hs_np[trim_left : max(trim_left, t_len - trim_right)]
                else:
                    hs_trimmed = hs_np[trim_left:]

                layer_buffers[l_idx].append(hs_trimmed)

            start += step_samples
            chunk_idx += 1

    # 各層のバッファを時間軸 (axis=0) で連結 -> dict {layer_idx: (Total_T, D)}
    all_layers = {
        l_idx: np.concatenate(buf, axis=0)
        for l_idx, buf in enumerate(layer_buffers)
    }
    return all_layers


def main():
    print(f"Using device: {device}")
    print(f"Loading audio: {AUDIO_PATH}")
    wav = load_audio(AUDIO_PATH, target_sr=SAMPLE_RATE)
    print(f"Audio duration: {len(wav) / SAMPLE_RATE:.2f} sec")

    for short_name, (model_id, is_ctc) in BASELINE_MODELS.items():
        print(f"\n--- Processing: {short_name} ({model_id}) ---")
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)

        if is_ctc:
            model = AutoModelForCTC.from_pretrained(model_id).to(device)
        else:
            model = AutoModel.from_pretrained(model_id).to(device)

        all_layers = extract_hidden_states_chunked(
            model=model,
            feature_extractor=feature_extractor,
            wav=wav,
            sr=SAMPLE_RATE,
            chunk_sec=CHUNK_SEC,
            overlap_sec=OVERLAP_SEC,
            is_ctc=is_ctc,
        )

        # モデルごとに保存（layer_0: CNN出力, layer_1〜12: 各Transformer層）
        save_path = os.path.join(OUTPUT_DIR, f"{short_name}_hidden_states.npz")
        np.savez_compressed(
            save_path,
            **{f"layer_{k}": v.astype(np.float32) for k, v in all_layers.items()}
        )

        print(f"Saved: {save_path}")
        print(f"  Num layers: {len(all_layers)}")
        print(f"  Shape of layer_6: {all_layers[6].shape}  (Frames, Dim)")

        # GPUメモリ解放
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()