#!/usr/bin/env python3
"""Build a Linux x86-64 runtime component for Layla, independently of the app."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def build(args):
    cpu = args.backend == 'cpu'
    options = [
        'cmake', '-S', ROOT, '-B', args.build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_SHARED_LIBS=ON', '-DGGML_BACKEND_DL=ON', '-DGGML_NATIVE=OFF',
        '-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON', '-DCMAKE_INSTALL_RPATH=$ORIGIN',
        '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_OPENSSL=OFF',
    ]
    if cpu:
        options += ['-DGGML_CPU=ON', '-DGGML_OPENMP=ON', '-DLLAMA_BUILD_COMMON=ON',
                    '-DLLAMA_BUILD_TOOLS=ON', '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_UI=OFF',
                    '-DGGML_CUDA=OFF', '-DGGML_VULKAN=OFF']
        targets = ['llama-server', 'ggml-cpu']
    elif args.backend == 'vulkan':
        options += ['-DGGML_CPU=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_BUILD_COMMON=OFF',
                    '-DLLAMA_BUILD_TOOLS=OFF', '-DGGML_CUDA=OFF', '-DGGML_VULKAN=ON']
        # Use the SDK for shader compilation, but link Ubuntu's system Vulkan loader.
        sdk = os.getenv('VULKAN_SDK')
        if sdk:
            options += [f'-DVulkan_INCLUDE_DIR={sdk}/include', f'-DVulkan_GLSLC_EXECUTABLE={sdk}/bin/glslc',
                        '-DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so', f'-DCMAKE_PREFIX_PATH={sdk}']
        targets = ['ggml-vulkan']
    else:
        options += ['-DGGML_CPU=OFF', '-DGGML_OPENMP=OFF', '-DLLAMA_BUILD_COMMON=OFF',
                    '-DLLAMA_BUILD_TOOLS=OFF', '-DGGML_CUDA=ON', '-DGGML_CUDA_NCCL=OFF',
                    f'-DCUDAToolkit_ROOT={args.cuda}', f'-DCMAKE_CUDA_COMPILER={args.cuda}/bin/nvcc']
        # CI uses ggml's complete architecture list. Local builds can target one GPU.
        if os.getenv('CUDAARCHS'):
            options.append('-DCMAKE_CUDA_ARCHITECTURES=' + os.environ['CUDAARCHS'])
        if os.getenv('GGML_CUDA_CCCL_VERSION'):
            options.append('-DGGML_CUDA_CCCL_VERSION=' + os.environ['GGML_CUDA_CCCL_VERSION'])
        targets = ['ggml-cuda']
    subprocess.run(options, check=True)
    subprocess.run(['cmake', '--build', args.build, '--target', *targets, '-j',
                    os.environ.get('JOBS', str(os.cpu_count() or 1))], check=True)


def stage(args):
    root = args.output / 'payload'
    root.mkdir(parents=True)
    binaries = args.build / 'bin'
    files = {}

    def add(source, relative):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        with target.open('rb') as stream:
            files[relative] = hashlib.file_digest(stream, 'sha256').hexdigest()

    if args.backend == 'cpu':
        add(binaries / 'llama-server', 'llama-server')
        add(binaries / 'libggml-cpu.so', 'libggml-cpu.so')
        # Actions archives flatten symlinks. Ship each shared object once by SONAME.
        for name in ('llama-server-impl', 'llama-common', 'llama', 'mtmd', 'ggml', 'ggml-base'):
            library = binaries / f'lib{name}.so'
            dynamic = subprocess.check_output(['readelf', '-d', library], text=True)
            soname = re.search(r'\(SONAME\).*\[([^]/]+)\]', dynamic)
            add(library, soname[1] if soname else library.name)
        add(ROOT / 'LICENSE', 'licenses/llama.cpp.txt')
        for path in sorted((ROOT / 'licenses').glob('LICENSE*')):
            add(path, 'licenses/' + path.name)
        subprocess.run([root.resolve() / 'llama-server', '--list-devices'], cwd=root, check=True)
    elif args.backend == 'vulkan':
        add(binaries / 'libggml-vulkan.so', 'backends/vulkan/libggml-vulkan.so')
    else:
        major = args.backend[4:]
        folder = 'backends/' + args.backend + '/'
        add(binaries / 'libggml-cuda.so', folder + 'libggml-cuda.so')
        for library in ('cudart', 'cublas', 'cublasLt'):
            name = f'lib{library}.so.{major}'
            add(args.cuda / 'lib64' / name, folder + name)
        add(args.cuda / 'EULA.txt', folder + 'EULA.txt')

    manifest = dict(layout=1, platform='linux-x64', backend=args.backend,
                    revision=args.revision, files=files)
    (args.output / 'component.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=['cpu', 'cuda12', 'cuda13', 'vulkan'])
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='fresh component directory')
    parser.add_argument('--revision', required=True)
    parser.add_argument('--cuda', type=Path, default=os.getenv('CUDA_HOME', '/usr/local/cuda'))
    args = parser.parse_args()
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        parser.error('Linux x86-64 required')
    build(args)
    stage(args)
