import os
import pytest
import tempfile
import yaml
from cuepy.job_queue import Job, JobQueue
from cuepy.gpu_pool import GPU, GPUPool, GPUState

@pytest.fixture
def sample_job():
    """Returns a basic Job object."""
    return Job(
        id="test_job_1",
        script="/tmp/train.py",
        args=["--epochs", "10"],
        gpu_req=1
    )

@pytest.fixture
def sample_gpu():
    """Returns a basic GPU object."""
    return GPU(id=0, name="Tesla T4")

@pytest.fixture
def populated_pool():
    """Returns a pool with 2 idle GPUs."""
    pool = GPUPool()
    pool.add_gpu(GPU(id=0, name="GPU-0"))
    pool.add_gpu(GPU(id=1, name="GPU-1"))
    return pool

@pytest.fixture
def temp_config_file():
    """Creates a temporary valid config file and returns its path."""
    data = {
        "config": {"log_dir": "logs/test"},
        "experiments": [
            {
                "name": "test_exp",
                "script": "train.py",
                "runs": [{"args": "--lr 0.01"}]
            }
        ]
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as tmp:
        yaml.dump(data, tmp)
        path = tmp.name
        
    yield path
    
    # Cleanup after test
    if os.path.exists(path):
        os.remove(path)