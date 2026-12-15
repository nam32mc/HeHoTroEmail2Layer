import os
import subprocess
import sys

def run_command(cmd):
    print(f"\nExecuting command: {cmd}\n", flush=True)
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in iter(process.stdout.readline, ''):
        sys.stdout.write(line)
        sys.stdout.flush()
    process.stdout.close()
    return_code = process.wait()
    if return_code != 0:
        print(f"Command failed with exit code: {return_code}", flush=True)
        # We don't raise error immediately to allow other steps to try, or we can raise to stop.
        # Let's raise so we know if training failed.
        raise subprocess.CalledProcessError(return_code, cmd)

def main():
    # Use python executable in venv to run nbconvert and force the registered kernel
    venv_python = os.path.join(".venv", "Scripts", "python.exe")
    kernel_arg = "--ExecutePreprocessor.kernel_name=dss_cuda_env"
    
    try:
        # Step 1: Train DeBERTa-v3-large
        print("========================================", flush=True)
        print("STEP 1: TRAINING DEBERTA-V3-LARGE", flush=True)
        print("========================================", flush=True)
        run_command(f'"{venv_python}" -m nbconvert --to notebook --execute {kernel_arg} --inplace V6_07A_Train_Layer2_DeBERTa.ipynb')
    except Exception as e:
        print(f"DeBERTa Training failed: {e}", flush=True)
        
    try:
        # Step 2: Train Llama-3 8B LoRA
        print("========================================", flush=True)
        print("STEP 2: TRAINING LLAMA-3 8B (QLoRA)", flush=True)
        print("========================================", flush=True)
        run_command(f'"{venv_python}" -m nbconvert --to notebook --execute {kernel_arg} --inplace V6_07B_Train_Layer2_LLM_LoRA.ipynb')
    except Exception as e:
        print(f"Llama-3 Training failed: {e}", flush=True)
        
    try:
        # Step 3: Run Ultimate Showdown (Evaluation)
        print("========================================", flush=True)
        print("STEP 3: RUNNING ULTIMATE SHOWDOWN EVALUATION", flush=True)
        print("========================================", flush=True)
        run_command(f'"{venv_python}" -m nbconvert --to notebook --execute {kernel_arg} --inplace V6_09_The_Ultimate_Showdown_LLMs.ipynb')
    except Exception as e:
        print(f"Showdown Evaluation failed: {e}", flush=True)

    print("\n========================================", flush=True)
    print("ALL PIPELINE STEPS COMPLETED!", flush=True)
    print("========================================", flush=True)

if __name__ == "__main__":
    main()
