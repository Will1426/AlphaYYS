"""同时支持整目录作为包导入，以及从目录直接导入 bot。"""
import importlib
import sys

# 旧版各模块按文件名导入同目录依赖。加载结束即恢复调用者原先的同名模块。
_names = ('gear', 'feat', 'infer', 'lineup', 'pilot', 'draftnn', 'core')
_pre = {n: sys.modules.get(n) for n in _names}
try:
    for _name in _names:
        sys.modules[_name] = importlib.import_module('.' + _name, __name__)
    from .bot import Bot
finally:
    for _name, _module in _pre.items():
        if _module is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _module
    del _pre, _names, _name, _module

__all__ = ['Bot']
