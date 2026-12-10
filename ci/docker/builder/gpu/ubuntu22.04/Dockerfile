FROM nvidia/cuda:13.2.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV CMAKE_VERSION="v3.30.5"
ENV CMAKE_TAR="cmake-3.30.5-linux-x86_64.tar.gz"
ENV CCACHE_VERSION="v4.9.1"
ENV CCACHE_DIR="ccache-4.9.1-linux-x86_64"
ENV CCACHE_TAR="ccache-4.9.1-linux-x86_64.tar.xz"

RUN apt update \
    && apt install -y ca-certificates apt-transport-https software-properties-common lsb-release \
    && add-apt-repository -y ppa:ubuntu-toolchain-r/test \
    && apt update \
    && apt install -y --no-install-recommends wget curl git make gfortran gcc g++ swig \
    && apt install -y gcc-13 g++-13 \
    && apt install -y python3.11 python3.11-dev python3.11-distutils \
    && apt install -y python3-setuptools \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-11 110 \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 130 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-11 110 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-13 130 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 310 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 311 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3 \
    && export PATH=$PATH:$HOME/.local/bin \
    && pip3 install wheel \
    && apt remove --purge -y \
    && rm -rf /var/lib/apt/lists/*

# install cmake, ccache and Python BF16 dtype support
RUN cd /tmp \
    && wget https://github.com/Kitware/CMake/releases/download/${CMAKE_VERSION}/${CMAKE_TAR} \
    && tar --strip-components=1 -xz -C /usr/local -f ${CMAKE_TAR} \
    && rm -f ${CMAKE_TAR} \
    && wget https://github.com/ccache/ccache/releases/download/${CCACHE_VERSION}/${CCACHE_TAR} \
    && tar -xf ${CCACHE_TAR} \
    && cp ${CCACHE_DIR}/ccache /usr/local/bin \
    && rm -f ${CCACHE_TAR} \
    && pip3 install 'numpy>=2,<3' ml-dtypes

# install knowhere dependancies
RUN apt update \
    && apt install -y libopenblas-openmp-dev libcurl4-openssl-dev libaio-dev libevent-dev lcov \
    && pip3 install conan==2.33.0 \
    && conan profile detect --force \
    && conan remote add default-conan-local2 https://milvus01.jfrog.io/artifactory/api/conan/default-conan-local2
# clone knowhere repo and build to update .conan2
RUN git clone https://github.com/zilliztech/knowhere.git \
    && cd knowhere \
    && make build WITH_GPU=True \
    && cd .. && rm -rf knowhere
