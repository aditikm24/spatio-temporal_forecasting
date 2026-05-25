import re

def add_logging(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    logging_setup = """import logging
import datetime
import sys

# Setup logging
log_filename = f"execution_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(sys.stdout)
    ]
)
"""
    # Insert logging setup after the first import or at the beginning
    if '# %%' in content:
        content = content.replace('# %%', '# %%\n' + logging_setup, 1)
    else:
        content = logging_setup + '\n' + content
        
    # Replace all print( with logging.info(
    content = content.replace('print(', 'logging.info(')
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print("Logging added to main.py")

if __name__ == "__main__":
    add_logging('main.py')
