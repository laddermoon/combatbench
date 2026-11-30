# 命名空间合并：mimickit 拷贝件需要 envs.base_env，
# 项目仿真器需要 envs.humanoid28——__path__ 双源解析
import os as _os
_repo_envs = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..', '..', 'envs'))
if _os.path.isdir(_repo_envs) and _repo_envs not in __path__:
    __path__.append(_repo_envs)
