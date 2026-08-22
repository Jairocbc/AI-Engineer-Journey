import logging
import sys

def get_logger(name: str):
    logger = logging.getLogger(name)
    if not logger.hasHandlers():
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        
        # Salida por consola
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        # Salida a archivo log
        fh = logging.FileHandler("api_production.log")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
    return logger
