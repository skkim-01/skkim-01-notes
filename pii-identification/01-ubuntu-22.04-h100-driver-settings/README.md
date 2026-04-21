# Ubuntu 22.04.3 LTS H100 Driver Settings

> **Summary** — Installation log for NVIDIA driver 535.161.08, CUDA Toolkit
> 12.1, and NVIDIA Fabric Manager 535 on an H100 system running Ubuntu
> 22.04.3 LTS. Covers removal of previous drivers, driver + toolkit install
> via `.run` files, MIG enable test, Fabric Manager setup, and persistence
> mode. Includes the debugging trace for the `Error 802: system not yet
> initialized` issue that surfaced during CUDA initialization with PyTorch.
> An `Errata` section at the bottom records mistakes and outdated steps
> found in later review; the body above is preserved as originally written.
>
> **Language**: Korean · **작성일**: 2024년 5월

## Version

- NVIDIA driver: 535.161.08
- CUDA Toolkit: 12.1
- NVIDIA Fabric Manager: 535

## Uninstall previous drivers

### step1

```bash
sudo apt-get --purge -y remove 'cuda*'
sudo apt-get --purge -y remove 'nvidia*'
sudo apt-get --purge -y remove "*nvidia*"
sudo apt-get autoremove --purge cuda
```

### step2

```bash
sudo rm -rf /usr/local/cuda*
sudo /usr/local/cuda-xx.x/bin
sudo /usr/bin/nvidia-uninstall
```

### reboot

```bash
sudo reboot
```

## NVIDIA driver download center (데이터센터 선택)

<https://www.nvidia.com/Download/index.aspx?lang=en-us>

![](./assets/media/image22.png)

search 버튼 클릭 시

![](./assets/media/image21.png)

링크 복사 후 다운로드

```bash
# driver 파일 다운로드
wget https://us.download.nvidia.com/tesla/535.161.08/NVIDIA-Linux-x86_64-535.161.08.run

# +x
sudo chmod 755 NVIDIA-Linux-x86_64-535.161.08.run

# install
sudo ./NVIDIA-Linux-x86_64-535.161.08.run
```

## 설치 진행

![](./assets/media/image23.png)

![](./assets/media/image4.png)

32비트 호환 라이브러리 설치 여부

![](./assets/media/image2.png)

vulkan loader 미탐지: 설치 필요 (나중에 필요하면 하면 될 듯)

```bash
apt isnstall vulkan-loader
apt isnstall vulkan-icd-loader
```

![](./assets/media/image1.png)

DKMS: 커널 및 드라이버 업데이트 방지

![](./assets/media/image25.png)

![](./assets/media/image6.png)

![](./assets/media/image5.png)

![](./assets/media/image7.png)

![](./assets/media/image19.png)

설치 완료 후 재부팅

## Driver 설치 확인

```bash
nvidia-smi
```

![](./assets/media/image13.png)

## Driver toolkit 설치

- <https://docs.nvidia.com/cuda/cuda-quick-start-guide/index.html#ubuntu-x86-64-run>
- <https://developer.nvidia.com/cuda-12-1-0-download-archive?target_os=Linux&target_arch=x86_64&Distribution=Ubuntu&target_version=22.04&target_type=runfile_local>

![](./assets/media/image24.png)

![](./assets/media/image15.png)

### 호환성 확인

확인됨

<https://docs.nvidia.com/deploy/cuda-compatibility/index.html#cuda-11-and-later-defaults-to-minor-version-compatibility>

![](./assets/media/image11.png)

```bash
wget https://developer.download.nvidia.com/compute/cuda/12.1.0/local_installers/cuda_12.1.0_530.30.02_linux.run
sudo chmod 755 cuda_12.1.0_530.30.02_linux.run
sudo ./cuda_12.1.0_530.30.02_linux.run
```

accept 입력

![](./assets/media/image20.png)

> ***Driver 선택 절대 하면 안됨: driver 선택 시 nvidia driver가 교체되는 것 확인***

![](./assets/media/image12.png)

kernel object와 nvidia-fs는 설정하지 않고 진행

이미 설치된 툴킷을 확인하여 그냥 upgrade all 선택

![](./assets/media/image16.png)

![](./assets/media/image3.png)

```text
===========
= Summary =
===========

Driver:   Installed
Toolkit:  Installed in /usr/local/cuda-12.1/

Please make sure that
 -   PATH includes /usr/local/cuda-12.1/bin
 -   LD_LIBRARY_PATH includes /usr/local/cuda-12.1/lib64, or, add /usr/local/cuda-12.1/lib64 to /etc/ld.so.conf and run ldconfig as root

To uninstall the CUDA Toolkit, run cuda-uninstaller in /usr/local/cuda-12.1/bin
To uninstall the NVIDIA Driver, run nvidia-uninstall
Logfile is /var/log/cuda-installer.log
```

```bash
$ ls -al | grep cuda
lrwxrwxrwx  1 root root   21 May 15 19:47 cuda -> /usr/local/cuda-12.1/
drwxr-xr-x 17 root root 4096 May 15 19:47 cuda-12.1

$ nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2023 NVIDIA Corporation
Built on Tue_Feb__7_19:32:13_PST_2023
Cuda compilation tools, release 12.1, V12.1.66
Build cuda_12.1.r12.1/compiler.32415258_0
```

여전히 동일한 문제 발생

- Error 802: system not yet initialized

```text
/data/msp/pyroot/.torchtest/lib/python3.10/site-packages/torch/cuda/__init__.py:118: UserWarning: CUDA initialization: CUDA driver initialization failed, you might not have a CUDA gpu. (Triggered internally at ../c10/cuda/CUDAFunctions.cpp:108.)
  return torch._C._cuda_getDeviceCount() > 0
```

![](./assets/media/image10.png)

```text
PyTorch Version: 2.3.0+cu121
CUDA Version: 12.1
/data/msp/pyroot/.torchtest/lib/python3.10/site-packages/torch/cuda/__init__.py:118: UserWarning: CUDA initialization: Unexpected error from cudaGetDeviceCount(). Did you run some cuda functions before calling NumCudaDevices() that might have already set an error? Error 802: system not yet initialized (Triggered internally at ../c10/cuda/CUDAFunctions.cpp:108.)
  return torch._C._cuda_getDeviceCount() > 0
CUDA Available: False
```

### Troubleshoot

<https://forums.developer.nvidia.com/t/unexpected-error-from-cudagetdevicecount-did-you-run-some-cuda-functions-before-calling-numcudadevices-that-might-have-already-set-an-error-erro/271985>

![](./assets/media/image9.png)

## MIG enable 테스트

fabric manager 설치 전 MIG mode로 실행되는지 확인하는 테스트 진행

```bash
# enable
sudo nvidia-smi -mig 1

# disable
sudo nvidia-smi -i 0 -mig 0

# reset
sudo nvidia-smi -i 0 -r
```

![](./assets/media/image14.png)

인스턴스까지 만들면 진행 가능

## NVIDIA fabric manager 설치 (재부팅 필수)

- <https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/>
- <https://github.com/NVIDIA/apt-packaging-fabric-manager?tab=readme-ov-file#installation>

```bash
sudo apt-get install cuda-drivers-fabricmanager-535
sudo service nvidia-fabricmanager start
sudo service nvidia-fabricmanager status
```

![](./assets/media/image8.png)

## DGCM 설치 (필요 없음)

<https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/getting-started.html>

설치를 필수적으로 해야 하는지 모르겠으나 설치함

## 재부팅

버전, 에러 로그 및 현상이 동일한 것으로 판단됨

- <https://forums.developer.nvidia.com/t/not-able-to-run-ai-workloads-on-h100-gpu/280152>
- <https://forums.developer.nvidia.com/t/error-running-cuda-on-vm-with-gpu-passthrough-cuda-get-device-name-returns-802-not-initialized/292218>

## 퍼시스턴스 모드 온

```bash
sudo nvidia-smi -pm 1
```

## Nvidia-container-toolkit 설치

```bash
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)

curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -

curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit

sudo systemctl restart docker
```

---

## 2024. 07. 17 업데이트: fabric manager 업데이트

2024. 07. 09일자로 NVIDIA-SMI 535.183.06 버전의 fabricmanager 패키지가 release되어 설치 진행

- <https://www.ubuntuupdates.org/package/canonical_kernel_team/jammy/main/base/fabric-manager-535>

![](./assets/media/image18.png)

`.deb` 파일 다운로드 후 패키지 설치

- <https://launchpad.net/~canonical-kernel-team/+archive/ubuntu/ppa/+packages>

![](./assets/media/image17.png)

---

## Errata (오류 및 보완 사항)

본 문서는 2024년 5월 작성 당시의 실제 진행 기록이며 본문은 원본 그대로 보존합니다. 이후 공개 정리 과정에서 발견된 오류·누락·outdated 항목을 아래에 분리하여 기록합니다.

### 사실 오류

- **DKMS 설명이 반대로 적힘**
  본문: `DKMS: 커널 및 드라이버 업데이트 방지`
  실제 DKMS(Dynamic Kernel Module Support)는 **커널이 업데이트될 때 NVIDIA 드라이버 모듈을 자동으로 재컴파일**하여 호환성을 유지하는 메커니즘입니다. "업데이트 방지"가 아니라 "업데이트 후 호환성 자동 유지"가 맞습니다.

### 명령어 오타

- `apt isnstall vulkan-loader` / `apt isnstall vulkan-icd-loader`
  → 정확한 명령은 `apt install`.
- `## DGCM 설치` 섹션 제목
  → 정확한 약자는 **DCGM** (Data Center GPU Manager).

### 의도가 불명확한 줄

- `step2`의 `sudo /usr/local/cuda-xx.x/bin`
  명령어가 아니라 디렉터리 경로입니다. 원래 의도가 toolkit 제거 명령(`sudo /usr/local/cuda-xx.x/bin/cuda-uninstaller`)이었을 가능성이 높지만 작성 당시 의도는 확정 불가.

### 누락된 단계

- **CUDA 환경 변수 설정 누락**
  설치 Summary에 안내된 `PATH`, `LD_LIBRARY_PATH` 설정이 본문에 빠져 있습니다. 미설정 시 `nvcc` 인식 실패 및 라이브러리 링크가 깨집니다.
  ```bash
  echo 'export PATH=/usr/local/cuda-12.1/bin:$PATH' >> ~/.bashrc
  echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
  source ~/.bashrc
  ```
- **fabric manager 자동 시작(`enable`) 누락**
  본문에는 `service ... start`만 있어 재부팅 후 수동 기동이 필요합니다. 이는 Error 802 재발의 원인이 될 수 있습니다.
  ```bash
  sudo systemctl enable nvidia-fabricmanager
  ```

### Outdated (작성 시점에는 정상)

- **`apt-key add` deprecated**
  Ubuntu 22.04부터 `apt-key`는 deprecated. 현재 표준은 keyring 파일을 `/usr/share/keyrings/`에 두고 `sources.list`에 `signed-by=`로 명시하는 방식입니다.
- **nvidia-docker 저장소 URL 이전**
  NVIDIA가 `nvidia.github.io/nvidia-docker/`에서 `nvidia.github.io/libnvidia-container/`로 저장소를 이전했습니다. 현행 NVIDIA Container Toolkit 설치 가이드는 NVIDIA 공식 문서를 참고하세요.
