import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify, render_template
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
import json

app = Flask(__name__)
MODEL_CACHE = {}

def get_model_and_tokenizer(model_name):
    """Loads a model and tokenizer from Hugging Face, with caching."""
    if model_name in MODEL_CACHE:
        return MODEL_CACHE[model_name]
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            model.config.pad_token_id = model.config.eos_token_id
        MODEL_CACHE[model_name] = (model, tokenizer)
        return model, tokenizer
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        return None, None

def calculate_metrics(logits, ids, model):
    """Calculates entropy and EMD."""
    shifted_logits = logits[:-1, :]
    shifted_ids = ids[1:]

    probabilities = torch.softmax(shifted_logits, dim=-1)
    log_probs = torch.log_softmax(shifted_logits, dim=-1)

    # Entropy
    entropy = -torch.sum(probabilities * log_probs, dim=-1).cpu().numpy()
    max_entropy = np.log(model.config.vocab_size)
    normalized_entropy = (entropy / max_entropy).tolist()
    final_entropies = [0.0] + normalized_entropy

    # Earth Mover's Distance (vectorized)
    token_embeddings = model.get_output_embeddings().weight.detach()
    token_embeddings_norm = F.normalize(token_embeddings, p=2, dim=1)
    actual_token_embeddings = token_embeddings_norm[shifted_ids]
    
    cosine_sim_matrix = torch.matmul(actual_token_embeddings, token_embeddings_norm.T)
    cost_matrix = 1 - cosine_sim_matrix
    
    emd_values = torch.sum(probabilities * cost_matrix, dim=1).cpu().numpy().tolist()
    final_emd = [0.0] + emd_values

    return {
        "entropy": final_entropies,
        "emd": final_emd,
        "probabilities": probabilities,
        "token_embeddings": token_embeddings_norm
    }

def get_top_k(probabilities, tokenizer, top_k, full_ids, token_embeddings):
    """Gets the top-k predicted tokens for each position."""
    top_k_results = [[{"token": "[N/A]", "prob": "0.0", "cosine_sim": "N/A"}]] # Placeholder for first token
    shifted_ids = full_ids[1:]

    for i in range(probabilities.shape[0]):
        probs, indices = torch.topk(probabilities[i], top_k)
        
        # Cosine similarity calculation
        actual_token_embedding = token_embeddings[shifted_ids[i]]
        predicted_token_embeddings = token_embeddings[indices]
        cosine_sims = F.cosine_similarity(actual_token_embedding.unsqueeze(0), predicted_token_embeddings)

        top_k_tokens = [
            {
                "token": tokenizer.decode([idx]), 
                "prob": f"{p:.4f}",
                "cosine_sim": f"{sim:.4f}"
            }
            for p, idx, sim in zip(probs, indices, cosine_sims)
        ]
        top_k_results.append(top_k_tokens)
    return top_k_results

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.json
    model_name = data.get('model_name', 'gpt2')
    messages_str = data.get('messages', '[]')
    generate = data.get('generate', False)
    top_k = data.get('top_k', 15)

    # Generation parameters
    max_new_tokens = data.get('max_new_tokens', 50)
    temperature = data.get('temperature', 0.7)
    gen_top_k = data.get('gen_top_k', 50)

    try:
        messages = json.loads(messages_str)
    except json.JSONDecodeError:
        return jsonify({"error": "Invalid JSON format."}), 400

    model, tokenizer = get_model_and_tokenizer(model_name)
    if model is None:
        return jsonify({"error": f"Model '{model_name}' not found."}), 404

    try:
        input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=generate, return_tensors="pt")
    except Exception as e:
        return jsonify({"error": f"Failed to apply chat template: {e}."}), 400

    if generate:
        generated_ids = model.generate(
            input_ids, 
            max_new_tokens=max_new_tokens, 
            do_sample=True, 
            temperature=temperature, 
            top_k=gen_top_k
        )
        full_ids = generated_ids[0]
    else:
        full_ids = input_ids[0]

    with torch.no_grad():
        logits = model(full_ids.unsqueeze(0)).logits.squeeze(0)

    metrics = calculate_metrics(logits, full_ids, model)
    token_embeddings = metrics.pop("token_embeddings")
    top_k_results = get_top_k(metrics.pop("probabilities"), tokenizer, top_k, full_ids, token_embeddings)
    all_tokens = [tokenizer.decode([tok_id]) for tok_id in full_ids]

    return jsonify({
        "tokens": all_tokens,
        "top_k_data": top_k_results,
        **metrics
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
