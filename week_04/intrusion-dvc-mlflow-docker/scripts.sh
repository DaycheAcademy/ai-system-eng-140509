docker exec -it intrusion_detection_mlops bash

# Inside the container
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"

# Run all stages
dvc repro

# Or run individual stages
python scripts/train.py --stage preprocess
python scripts/train.py --stage train
python scripts/evaluate.py

python scripts/predict.py \
    --data data/raw/intrusion.csv \
    --model models/best_model.pth \
    --output predictions/predictions.csv

http://localhost:5001

# Inside the container
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root

# List experiments
mlflow experiments list

# Search runs
mlflow runs list --experiment-id 0

dvc add data/raw/intrusion.csv
git add data/raw/intrusion.csv.dvc
git commit -m "Add training data"

dvc add models/best_model.pth
git add models/best_model.pth.dvc
git commit -m "Add trained model v1"

dvc pull

dvc push

# Check DVC status
dvc status

# Check DVC configuration
dvc config --list

# Check MLflow server
curl http://localhost:5001

# Restart MLflow UI
docker-compose restart mlflow-ui

