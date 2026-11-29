# Building the decoder library

`app/fold3.cu` is one source for three builds:

| Build | Used for | How |
|---|---|---|
| GPU | The real decoder | Nothing to do. CuPy hands `fold3.cu` to NVIDIA's runtime compiler (NVRTC) when the app starts and keeps the result in its cache. |
| `app/fold3.dll` | CPU fallback on Windows (no NVIDIA card) | Checked in. Rebuild only if `fold3.cu` changes. |
| `app/libfold3.so` | CPU build on Linux (development and tests) | Not checked in. |

## Windows DLL

Built with the Zig toolchain's C++ compiler, which cross-compiles from any system. The Python package is the easiest way to get it:

```
pip install ziglang==0.13.0
cd app
python -m ziglang c++ -x c++ -O3 -shared -target x86_64-windows-gnu fold3.cu -o fold3.dll
```

It takes about a minute and a half and prints a few warnings from the compiler's own headers. Delete the `fold3.lib` and `fold3.pdb` files it leaves next to the DLL.

## Linux

```
cd app
g++ -x c++ -O3 -shared -fPIC fold3.cu -o libfold3.so
```

## Check

`Supplemental\Check setup.bat` loads the CPU library and, on the GPU, decodes a stored field of real signal (`app/selftest_field.npz`) and compares it with the stored reference. The app repeats the GPU test at every start ("GPU self-test: 100.000% of a stored field matches the reference").
