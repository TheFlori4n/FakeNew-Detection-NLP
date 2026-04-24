import requests
from pathlib import Path

BASE_DIR = Path(__file__).parent
# print(BASE_DIR)


from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch

# ======================
# Load model
# ======================
# MODEL_PATH = "final_model" 

# tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
# model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.to(device)
# model.eval()


# # ======================
# # Prediction function
# # ======================
# def predict_claim(claim, evidence, max_length=128):

#     # format input cho T5
#     input_text = (
#         f"claim: {claim} "
#         f"evidence: {evidence} "
#         f"task: verify claim and explain"
#     )

#     inputs = tokenizer(
#         input_text,
#         return_tensors="pt",
#         truncation=True,
#         padding=True,
#         max_length=512
#     ).to(device)

#     # generate output
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_length=max_length,
#             num_beams=4,
#             early_stopping=True
#         )

#     prediction = tokenizer.decode(
#         outputs[0],
#         skip_special_tokens=True
#     )

#     return prediction


# # ======================
# # Test example
# # ======================
# if __name__ == "__main__":

#     claim = "The Eiffel Tower is located in Berlin."
#     evidence = "The Eiffel Tower is a famous landmark located in Paris, France."

#     result = predict_claim(claim, evidence)

#     print("\n===== MODEL OUTPUT =====")
#     print(result)
