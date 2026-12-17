#!/usr/bin/env python3
"""v2 全量动作库构建入口。

产物写入 out/;ELITE 子集使用 build_clips_elite.py,产物写入 out_elite/,两套结果互不覆盖。
复现: python3 build_clips.py
"""
import os
from clip_pipeline import HERE, build_library

OUT = os.path.join(HERE, 'out')

if __name__ == '__main__':
    build_library(OUT)
