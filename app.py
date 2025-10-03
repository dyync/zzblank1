import argparse
import uvicorn
import json
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from datetime import datetime
import os
import torch
import pynvml
import gc
from transformers import AutoModelForCausalLM




def initialize_nvml():
    try:
        pynvml.nvmlInit()
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [initialize_nvml] NVML initialized successfully.')
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [initialize_nvml] Failed to initialize NVML: {e}')

initialize_nvml()


def cuda_support_bool():
    try:
        res_cuda_support = torch.cuda.is_available()
        if res_cuda_support:
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [cuda_support_bool] CUDA found')
        else:
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [cuda_support_bool] CUDA not supported!')
        return res_cuda_support
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [cuda_support_bool] {e}')
        return False


def cuda_device_count():
    try:
        res_gpu_int = torch.cuda.device_count()
        res_gpu_int_arr = [i for i in range(res_gpu_int)]
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [cuda_support_bool] {str(res_gpu_int)}x GPUs found {res_gpu_int_arr}')
        return res_gpu_int_arr
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [cuda_device_count] Failed to get device_count. Using default [0]. Error: {e}')
        return [0]

gpu_int_arr = cuda_device_count()




app = FastAPI()
llm_instance = None
container_running = "nu"
             
@app.get("/")
async def root():
    return f'Hello from vllm server!'

@app.post("/status")
async def fnstatus(request: Request):
    try:
        req_data = await request.json()
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] >>>> [redis] req_data > {req_data}')
        return JSONResponse({"result_status": 200, "result_data": f'{container_running}'})
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return JSONResponse({"result_status": 500, "result_data": f'{e}'})


if __name__ == "__main__":
    import asyncio
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=str, default="a_001", help="User who deployed this instance.")
    parser.add_argument("--public", type=int, default="1", help="Whether this instance is public or private.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="ID of the model.")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="Amout of tensors.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.91, help="Max GPU memory.")
    parser.add_argument("--max-model-len", type=int, default=2048, help="Max model length.")    
    parser.add_argument("--port", type=int, default=1370, required=True, help="Port to run the application on.")
    args = parser.parse_args()
    print(f' @@@ args: {args}')

    if args.user:
        print(f' @@@ args.user: {args.user}')
    if args.public:
        print(f' @@@ args.public: {args.public}')
    if args.model:
        print(f' @@@ args.model: {args.model}')
    if args.tensor_parallel_size:
        print(f' @@@ args.tensor_parallel_size: {args.tensor_parallel_size}')
    if args.gpu_memory_utilization:
        print(f' @@@ args.gpu_memory_utilization: {args.gpu_memory_utilization}')
    if args.max_model_len:
        print(f' @@@ args.max_model_len: {args.max_model_len}')
    if args.port:
        print(f' @@@ args.port: {args.port}')
    port = args.port
    print(f' @@@ starting unicorn on port: {port}')
    print(f' @@@ setting container_running = "ok" ..')
    container_running = "ok"
    print(f' @@@ set!')
    uvicorn.run(app, host="0.0.0.0", port=port)