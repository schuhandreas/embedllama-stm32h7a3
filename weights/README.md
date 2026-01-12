# Weights

This folder contains the binary assets used at build time that need to be downloaded from Hugging Face after repo cloning:
https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K

- `stories260K.bin` - TinyStories model weights
- `tok512.bin` - tokenizer vocabulary blob

They are pulled into the firmware via `objcopy` during the CMake build; no `.c`/`.h` is generated in source.

## Download from Hugging Face

### wget 

```bash
wget -O stories260K.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
wget -O tok512.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
```

### curl 

```bash
curl.exe -L -o stories260K.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
curl.exe -L -o tok512.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
```

## Sanity checks

Expected file sizes:
- `stories260K.bin`: 1,056,540 bytes
- `tok512.bin`: 6,227 bytes

Re-run `cube-cmake`/Ninja afterward to rebuild the embedded objects.
