# Omarchy Dictation

Two small models that turn speech into clean text on your own machine, without a GPU. [Omarchy](https://omarchy.org) runs them inside [Voxtype](https://voxtype.io).

- `speech.gguf` (348 MB) is Cohere Transcribe 2.0 Nano, tuned to keep to the speaker when other people are talking. The tuned weights are averaged with the original (60/40) and quantized to 4 bits, with the tensors Voxtype can't read at 5 bits kept at 6. It needs Voxtype 1.4.3 or later.
- `cleanup.bin` (110 MB) is an 8-bit ELECTRA-base that marks each word keep or delete. It takes out "um"s, repeats and false starts, and can't add or change a word. **It only knows English and deletes real words in other languages.** `dictation-clean` runs it.

Both are attached to each [release](https://github.com/omacom/omarchy-dictation/releases).

## Cleaning up text

`dictation-clean` reads text and prints it cleaned up. It also writes numbers, times, money and addresses the way people type them. It needs a C compiler with OpenMP, and PCRE2.

```bash
make
echo "Um, I think we should meet at four thirty p.m. on Tuesday." | ./dictation-clean cleanup.bin
# I think we should meet at 4:30 PM on Tuesday.
```

`make test CLEANUP=cleanup.bin` runs the tests.

## Using it in Voxtype

```toml
engine = "cohere"

[cohere]
model = "/path/to/speech.gguf"
language = "en"
gguf_backend = "cpu"

[output.post_process]
command = "/path/to/dictation-clean /path/to/cleanup.bin"
```

For any language but English, leave out `[output.post_process]`.

## Results

Share of words wrong after both steps, on English clips kept out of training:

| Clips | Words wrong |
| --- | --- |
| Real people talking (351) | 4.1% |
| Clean dictation (115) | 1.2% |
| Dictation with "um"s and corrections (103) | 6.5% |
| Other people talking in the background (50) | 9.3% |
| Noise (50) | 3.0% |

Most of the dictation clips are read by a synthetic voice from the same family (Kokoro) as some of the training speech, though not by the same voices. We had seen about 25 of the test sentences before finishing.

A 50-clip check took a median 0.07 s per clip for speech on an AMD laptop's CPU and 0.13 s on an Intel Core Ultra X7 358H.

On 40 recordings each of German, Spanish, French and Japanese, the tuned speech model was as accurate as the original to within 0.1 points, or better.

## Training data

- Speech: [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr) (CC BY 4.0), [DisfluencySpeech](https://huggingface.co/datasets/amaai-lab/DisfluencySpeech) (Apache 2.0) and speech made with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0). The labels are what the original model writes for the clean recording.
- Cleanup: DisfluencySpeech, [halo-dictation-cleanup-data](https://huggingface.co/datasets/hemlo231/halo-dictation-cleanup-data) (Apache 2.0), the rows of [dictation-disfluency-english](https://huggingface.co/datasets/addyo07/dictation-disfluency-english) marked Apache 2.0, CC0, public domain or synthetic, and sentences written by Qwen4. A larger DeBERTa-v3 model trained on the same data was its teacher. The scripts are in [training](training).

## License

The code is [MIT](LICENSE). The models are [Apache 2.0](LICENSE-models), as are the ones they were made from.
