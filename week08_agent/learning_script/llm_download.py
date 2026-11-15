"""
加载预训练模型到本地，并调用
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 指定模型id
model_id = "Qwen/Qwen1.5-0.5B-Chat"

# 设置设备，优先使用GPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()

context_window = ""

while(True):
    input_text = input("Q: ")
    if input_text == "END":
        break

    # 准备对话输入
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": f" 历史对话：{context_window}; \n 当前对话：{input_text}"}
    ]

    context_window += input_text + "\n "

    # 使用分词器的模板格式化输入
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # 编码输入文本
    model_inputs = tokenizer([text], return_tensors="pt", ).to(device)

    # 使用模型生成回答
    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens=512
    )

    # 将生成的Token Id 截取掉输入部分
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    # 解码生成的 Token ID
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    context_window += response + ";\n "
    print("A: " + response)

