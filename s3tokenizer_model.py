import s3tokenizer
import torch

class Model:
    def __init__(self, model="speech_tokenizer_v2_25hz", path=None, device='cpu'):
        self.tokenizer = s3tokenizer.load_model(model, download_root=path)
        self.device = device
        if device != 'cpu':
            self.tokenizer = self.tokenizer.cuda()

    def extract(self, audio):
        audio = s3tokenizer.load_audio(audio)
        mel = s3tokenizer.log_mel_spectrogram(audio)
        mels = [mel[:, i:i+6000] for i in range(0, mel.shape[1], 6000)]
        mels, mels_lens = s3tokenizer.padding(mels)
        codes, codes_lens = self.tokenizer.quantize(mels.to(self.device), mels_lens.to(self.device))
        codes = codes.flatten()[:codes_lens.sum()]
        return codes

    def extract_batch(self, audios, batch_size=32):
        all_mels = []
        audio_positions = []
        for audio in audios:
            mel = s3tokenizer.log_mel_spectrogram(s3tokenizer.load_audio(audio))
            mels = [mel[:, i:i+6000] for i in range(0, mel.shape[1], 6000)]
            all_mels.extend(mels)
            audio_positions.append(len(all_mels))

        mels, mels_lens = s3tokenizer.padding(all_mels)
        results = []

        for i in range(0, len(mels), batch_size):
            batch = mels[i:i+batch_size].to(self.device)
            batch_lens = mels_lens[i:i+batch_size].to(self.device)
            codes, codes_lens = self.tokenizer.quantize(batch, batch_lens)
            results.extend(codes[:l].flatten() for codes, l in zip(codes, codes_lens))

        return [torch.cat(results[start:end]) for start, end in zip([0] + audio_positions[:-1], audio_positions)]

if __name__ == '__main__':
    import sys

    model = Model(device='cuda')
    #print(extractor.extract_vq09(open(sys.argv[1], 'rb')))

    print([codes.shape for codes in model.extract_batch([open(audio, 'rb') for audio in sys.argv[1:] * 128])])
    #print([extractor.extract_vq09(open(audio, 'rb')).shape for audio in sys.argv[1:] * 128])
