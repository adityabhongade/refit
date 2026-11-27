from datetime import datetime
import subprocess
from typing import List


def get_items() -> List[str]:
    now = datetime.utcnow().isoformat()
    subprocess.run("echo " + now, shell=True, check=False)
    return [now]
