from .model_base import ModelBase

def construct_model_base(model_path: str, device_map=None) -> ModelBase:

    if 'vicuna' in model_path.lower():
        from .vicuna_model import VicunaModel
        return VicunaModel(model_path, device_map=device_map)
    if 'qwen' in model_path.lower():
        from .qwen_model import QwenModel
        return QwenModel(model_path, device_map=device_map)
    if 'llama-3' in model_path.lower():
        from .llama3_model import Llama3Model
        return Llama3Model(model_path, device_map=device_map)
    elif 'llama' in model_path.lower():
        from .llama2_model import Llama2Model
        return Llama2Model(model_path, device_map=device_map)
    elif 'gemma' in model_path.lower():
        from .gemma_model import GemmaModel
        return GemmaModel(model_path, device_map=device_map) 
    elif 'yi' in model_path.lower():
        from .yi_model import YiModel
        return YiModel(model_path, device_map=device_map)
    else:
        raise ValueError(f"Unknown model family: {model_path}")
