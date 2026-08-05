FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Replace the Git LFS pointer with real weights from HuggingFace Hub.
# Render doesn't pull LFS — this bakes the 268MB model into the image at build time.
RUN python -c "\
from huggingface_hub import hf_hub_download; \
import shutil; \
src = hf_hub_download('ad-kat/clinical-contradiction-detector', 'model.safetensors'); \
shutil.copy(src, 'models/deberta-clinical/model.safetensors')"

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]