# CUDA_VISIBLE_DEVICES=GPU-e20e6bca-e94d-5c04-c995-931f38558fcb nohup python inf.py > nohup.out &
# CUDA_VISIBLE_DEVICES=6 nohup python inf.py > nohup.out &
import torch
import gc

from vllm_inference import VLLMInferencer
# from pkg.inference.vllm_inference import VLLMInferencer

# load model
#base_model = '/data/msp/models/20240605_113953/1/0/gguf'
# base_model = '/data/msp/models/20240611_094032/0/1/gguf'
# base_model = '/data/msp/models/20240611_094032/1/0/gguf'
# base_model = '/data/msp/models/20240611_094032/1/1/gguf'

#base_model = '/data/msp/models/20240614_112206/0/0/gguf'
#base_model = '/data/msp/models/20240613_234732/0/0/gguf'
#base_model = '/data/msp/axolotl-finetune/axolotl/pii_output_qlora/merged'
# base_model = '/mnt/raid10/msp/skkim-01/.models/20240726_205849/0/0/gguf'

# base_model = '/mnt/raid10/msp/skkim-01/.models/20240729_190921/0/0/gguf'
# base_model = '/mnt/raid10/msp/skkim-01/.models/5.llama3-8b-c-sft/model_save_merged'
base_model = '/mnt/raid10/msp/skkim-01/cmd/ds_result/llama3-8b-v3-dm-kr-sft/model_save_merged'
# base_model = '/mnt/raid10/msp/skkim-01/.models/2.llama3-8b-sft/model_save_merged'

print(f'base_model: {base_model}')

from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.responses import JSONResponse, FileResponse
import time
import os

app = FastAPI()

hardcoded_api_key = '<REDACTED>'
hardcoded_public_ip = '<REDACTED>:8080'

@app.get("/ping")
def ping():
    return "pong"

@app.get("/info")
def info():
    # print(f'"temperature": {vllm.sampling_params.temperature}')
    # print(f'"top_p": {vllm.sampling_params.top_p}')
    # print(f'"max_tokens": {vllm.sampling_params.max_tokens}')
    
    return JSONResponse(content={
        "base_model": base_model,
        "sampling_params": {
            "temperature": vllm.sampling_params.temperature,
            "top_p": vllm.sampling_params.top_p,
            "max_tokens": vllm.sampling_params.max_tokens
        }
    })

@app.get("/playgrounds")
async def playgrounds():
    file_path = os.path.join(os.path.dirname(__file__), "playgrounds.html")
    return FileResponse(file_path)


@app.get("/playgrounds_dev")
async def playgrounds():
    file_path = os.path.join(os.path.dirname(__file__), "playgrounds_dev.html")
    return FileResponse(file_path)


@app.post("/invocations")
async def inference(request: Request, apiKey: str = Header(None)):
    start_time = time.time()
    
    # referer = request.headers.get("referer")
    # if referer and hardcoded_public_ip in referer:  # 동일 출처 URL로 변경 필요
    #     pass
    # else:
    #     if apiKey != hardcoded_api_key:
    #         raise HTTPException(status_code=401, detail="Invalid API Key")
    
    try:
        data = await request.json()
        raw_text = data['input_text']
        if(raw_text == ''):
            return JSONResponse(content={"generated_text": ""})    
        
        ext = vllm.inference(raw_text)
        end_time = time.time()
        processing_time = end_time - start_time
        print(f'#dbg \t [POST] /invocations \t elapsed: {processing_time:.2f}')
        return JSONResponse(content={"generated_text": ext})
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/set")
async def set_model(request: Request, apiKey: str = Header(None)):
    start_time = time.time()

    # referer = request.headers.get("referer")
    # if referer and hardcoded_public_ip in referer:  # 동일 출처 URL로 변경 필요
    #     pass
    # if apiKey != hardcoded_api_key:
    #     raise HTTPException(status_code=401, detail="Invalid API Key")
    
    try:
        data = await request.json()
        new_dev_path = data['model_path']
        if(new_dev_path == ''):
            raise HTTPException(status_code=400, detail=str("INVALID PATH"))
        
        global vllm, base_model
        vllm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        vllm = VLLMInferencer(model_path= new_dev_path)
        base_model = new_dev_path
        
        end_time = time.time()
        processing_time = end_time - start_time
        print(f'#dbg \t [POST] /models/set \t elapsed: {processing_time:.2f}')
        return JSONResponse(content={})
    
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))


# serve fastapi server
import uvicorn

if __name__ == '__main__':
    vllm = VLLMInferencer(model_path= base_model, tensor_parallel_size=1)
    uvicorn.run(app, host='0.0.0.0', port=8080)
