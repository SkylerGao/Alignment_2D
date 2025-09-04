import logging
import time
import os

from pathlib import Path

class Log_config():
    def __init__(self):
        self.log_function_start()
         
    def log_function_start(self):
        # 配置log信息的颜色，让打印的数据更清晰
        YELLOW = "\033[33m"
        RESET = "\033[0m" 
        logging.basicConfig(format=f'\n{YELLOW}[%(asctime)s %(levelname)s] {RESET}%(message)s', 
                            datefmt='%m/%d/%Y %H:%M:%S', 
                            level=logging.INFO)
