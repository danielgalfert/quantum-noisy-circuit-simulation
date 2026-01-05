import json
import os

## FUNCTIONS FOR WRITING AND LOADING RESULTS FROM FILE



def save_minimize_result(result, N, K, beta = 1.0):
    """
    Save optimization result to file.
    """
    folder = 'MER_jobs/simple_MER'
    os.makedirs(folder, exist_ok=True)
    
    data = {
        'lambda': result.x.tolist(),
        'fun': result.fun,
        'success': result.success,
        'message': result.message
    }
    
    file_path = os.path.join(folder, f"job_N_{N}_K_{K}_beta_{beta}.json")
    
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)


def load_minimize_result(N,K,beta = 1.0):
    """
    Load optimization result from file.
    """
    import numpy as np
    file_path = os.path.join('MER_jobs/simple_MER', f"job_N_{N}_K_{K}_beta_{beta}.json")
    with open(file_path, 'r') as f:
        data = json.load(f)
    data['lambda'] = np.array(data['lambda'])
    return data


def save_convergence_results(results, N,K, beta = 1.0):
    filename= f'MER_jobs/MER_convergence/convergence_job_N_{N}_K_{K}_beta_{beta}.json'
    results_clean = {int(k): [float(x) for x in v] for k, v in results.items()}
    
    with open(filename, "w") as f:
        json.dump(results_clean, f, indent=2)
def load_convergence_results(N,K, beta = 1.0):
    filename = f'MER_jobs/MER_convergence/convergence_job_N_{N}_K_{K}_beta_{beta}.json'
    with open(filename, "r") as f:
        results = json.load(f)
    
    results = {int(k): v for k, v in results.items()}
    return results
