int total_timeout_minutes = 120
def knowhere_wheel=''
pipeline {
    agent {
        kubernetes {
            cloud "new_ci_idc"
            inheritFrom 'default'
            yamlFile 'ci/pod/e2e-gpu.yaml'
            defaultContainer 'main'
        }
    }

    options {
        timeout(time: total_timeout_minutes, unit: 'MINUTES')
        buildDiscarder logRotator(artifactDaysToKeepStr: '30')
        parallelsAlwaysFailFast()
        disableConcurrentBuilds(abortPrevious: true)
        preserveStashes(buildCount: 10)
    }
    stages {
        stage("Build"){

            steps {
                container("main"){
                    script{
                        def date = sh(returnStdout: true, script: 'date +%Y%m%d').trim()
                        def gitShortCommit = sh(returnStdout: true, script: "echo ${env.GIT_COMMIT} | cut -b 1-7 ").trim()
                        version="${env.CHANGE_ID}.${date}.${gitShortCommit}"
                        sh "apt-get update || true"
                        sh "apt-get install -y build-essential libopenblas-openmp-dev libcurl4-openssl-dev libaio-dev libdouble-conversion-dev libevent-dev libgflags-dev unzip binutils patchelf"
                        sh "git config --global --add safe.directory '*'"
                        sh "git submodule update --recursive --init"
                        // Pin the tools that rewrite wheel ELF metadata so existing commits remain reproducible.
                        sh "python3 -m pip install -r python/requirements-wheel-build.txt conan==1.61.0 'numpy<2' bfloat16"
                        // sh "conan remote add default-conan-local https://milvus01.jfrog.io/artifactory/api/conan/default-conan-local"
                        sh "cmake --version"
                        sh "nvidia-smi --query-gpu=name --format=csv,noheader"
                        sh "./scripts/prepare_gpu_build.sh"
                        sh "mkdir build"
                        sh "cd build/ && conan install .. --build=missing -o with_diskann=True -o with_cuvs=True -s compiler.libcxx=libstdc++11 -s build_type=Release && conan build .."
                        sh "cd python && VERSION=${version} ./build_portable_wheel.sh"
                        dir('python/dist'){
                        knowhere_wheel=sh(returnStdout: true, script: 'ls | grep manylinux.*\\.whl').trim()
                        archiveArtifacts artifacts: "${knowhere_wheel}", followSymlinks: false
                        }
                        // stash knowhere info for rebuild E2E Test only
                        sh "echo ${knowhere_wheel} > knowhere.txt"
                        stash includes: 'knowhere.txt', name: 'knowhereWheel'
                    }
                }
            }
        }
        stage("Test"){
            steps {
                script{
                    if ("${knowhere_wheel}"==''){
                        dir ("knowhereWheel"){
                            try{
                                unstash 'knowhereWheel'
                                knowhere_wheel=sh(returnStdout: true, script: 'cat knowhere.txt | tr -d \'\n\r\'')
                            }catch(e){
                                error "No knowhereWheel info remained ,please rerun build to build new package."
                            }
                        }
                    }
                    checkout([$class: 'GitSCM', branches: [[name: '*/main']], extensions: [],
                    userRemoteConfigs: [[credentialsId: 'cardinal-github-read', url: 'https://github.com/zilliztech/knowhere-test.git']]])
                    dir('tests'){
                      unarchive mapping: ["${knowhere_wheel}": "${knowhere_wheel}"]
                      sh "apt-get update || true"
                      sh "apt-get install -y libopenblas-openmp-dev libaio-dev libdouble-conversion-dev libevent-dev"
                      sh "pip3 install ${knowhere_wheel}"
                      sh "cat requirements.txt | xargs -n 1 pip3 install"
                      sh "cp -r /home/data/milvus/ann_fbin ."
                      sh "pytest -v"
                    }
                }
            }
            post{
                always {
                    script{
                        sh 'cat tests/pytest.log'
                        archiveArtifacts artifacts: 'tests/pytest.log', followSymlinks: false
                    }
                }
            }
        }

    }
}
