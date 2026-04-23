from transformers import AutoTokenizer, AutoConfig
from peft import AutoPeftModelForCausalLM

"""
lora adapter id로 peftmodel을 불러와
merge_and_unload로 parent model로 변경한후
model, tokenizer, config를 target_path에 저장
"""
def merge_model_from_id(lora_adapter_id: str, target_path: str):
    peft_model = AutoPeftModelForCausalLM.from_pretrained(lora_adapter_id)
    merged_model = peft_model.merge_and_unload()

    merged_model.save_pretrained(target_path)

    config = AutoConfig.from_pretrained(target_path)
    config.save_pretrained(target_path)

    tokenizer = AutoTokenizer.from_pretrained(target_path)
    tokenizer.save_pretrained(target_path)


"""
adapter model을 불러와
merge_and_unload로 parent model로 변경한후
model, tokenizer, config를 target_path에 저장
"""
def merge_model(model: any, target_path: str):
    # peft_model = AutoPeftModelForCausalLM.from_pretrained(lora_adapter_id)
    try: 
        merged_model = model.merge_and_unload()

        merged_model.save_pretrained(target_path)

        config = AutoConfig.from_pretrained(target_path)
        config.save_pretrained(target_path)

        tokenizer = AutoTokenizer.from_pretrained(target_path)
        tokenizer.save_pretrained(target_path)
    except Exception as e:
        print(e)
        raise