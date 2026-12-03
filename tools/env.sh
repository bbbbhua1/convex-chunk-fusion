# Environment for Convex Chunk Fusion. Override any variable before sourcing.
#   PROJ: folder with this repository (code/), openpi/ and envs/
#   DATA: large files (checkpoints, results, figures)
export PROJ=${PROJ:-$HOME/convexopt_vla}
export DATA=${DATA:-$PROJ/data}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$PROJ/cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$PROJ/envs/uv-python}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$DATA/cache/openpi}
export HF_HOME=${HF_HOME:-$DATA/cache/hf}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# optional HTTP proxy for downloads: set PROXY_URL=http://host:port first
proxy_on() { export http_proxy=$PROXY_URL https_proxy=$PROXY_URL; }
proxy_off() { unset http_proxy https_proxy; }
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$PROJ/.libero}
