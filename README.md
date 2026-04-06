# 🤖 Customer Support RL Agent

A production-ready Reinforcement Learning system for automated customer support decision-making using OpenENV specification.

## 📋 Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Action Space](#action-space)
- [Reward Design](#reward-design)
- [Training](#training)
- [Deployment](#deployment)
- [API Reference](#api-reference)
- [Contributing](#contributing)

---

## 🎯 Overview

This project implements an end-to-end Reinforcement Learning environment for customer support automation. An RL agent learns to process customer support tickets and determine optimal actions (approve refund, deny, escalate, request more information) through rewards.

**Key Technologies:**
- **RL Framework**: Stable-Baselines3 (PPO)
- **Environment**: OpenENV-compliant Gymnasium wrapper
- **NLP**: DistilBERT embeddings for ticket representation
- **UI**: Gradio web interface
- **API**: FastAPI REST endpoints
- **Deployment**: Docker + Hugging Face Spaces compatible

---

## 💡 Problem Statement

Customer support teams handle thousands of tickets daily. Key challenges:

1. **Consistency**: Different agents make different decisions for similar tickets
2. **Efficiency**: Manual evaluation is time-consuming
3. **Quality**: Difficult to maintain quality standards across teams
4. **Scalability**: Hard to handle volume spikes

**Solution**: An RL agent that learns optimal decision-making patterns from data.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Customer Support RL System                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                ┌─────────────┼─────────────┐
                │             │             │
           ┌────▼────┐ ┌─────▼─────┐ ┌────▼─────┐
           │ Gradio  │ │ FastAPI   │ │ Training │
           │   UI    │ │   API     │ │ Pipeline │
           └────┬────┘ └─────┬─────┘ └────┬─────┘
                │             │             │
                └─────────────┼─────────────┘
                              │
                    ┌─────────▼──────────┐
                    │  Auto Agent Core   │
                    │  (PPO Model)       │
                    └─────────┬──────────┘
                              │
            ┌─────────────────┼─────────────────┐
            │                 │                 │
       ┌────▼────┐    ┌──────▼──────┐    ┌────▼────┐
       │ OpenENV │    │  Grader     │    │ Dataset │
       │  Env    │    │ (Reward)    │    │ Loader  │
       └─────────┘    └─────────────┘    └─────────┘
```

### Components

1. **Environment (env/environment.py)**
   - OpenENV-compliant implementation
   - Manages customer support tickets
   - Computes rewards
   - Tracks action sequences

2. **Gymnasium Wrapper (gym_wrapper.py)**
   - Converts environment to standard gym interface
   - Enables use with Stable-Baselines3
   - Supports vectorized environments

3. **Grader (graders/grader.py)**
   - Evaluates predicted vs ground truth sequences
   - Multiple scoring metrics
   - Detailed feedback generation

4. **Training Pipeline (train_rl_agent.py)**
   - PPO algorithm implementation
   - Progressive curriculum learning
   - Checkpointing and evaluation

5. **Auto Agent (run_auto_agent.py)**
   - Inference on new tickets
   - Integrates trained models
   - Batch processing support

6. **Interfaces**
   - **Gradio UI (ui.py)**: Interactive web interface
   - **FastAPI (server.py)**: RESTful API endpoints

---

## ✨ Features

### ✅ Core Features

- **OpenENV Compliant**: Follows OpenENV specification
- **Gymnasium Compatible**: Works with Stable-Baselines3 and modern RL frameworks
- **Text Embeddings**: DistilBERT-based state representation
- **Multi-difficulty Support**: Easy/Medium/Hard task levels
- **Curriculum Learning**: Progressive training across difficulties
- **Comprehensive Grading**: Multiple evaluation metrics

### ✅ Training Features

- **PPO Algorithm**: State-of-the-art policy gradient method
- **Parallel Environments**: Vectorized training for efficiency
- **Reward Shaping**: Advanced reward design
- **Checkpointing**: Save best models during training
- **Tensorboard Logging**: Detailed training metrics

### ✅ Evaluation Features

- **Exact Match Scoring**: Sequence correctness
- **Partial Match Scoring**: Action set similarity
- **Sequence Order Scoring**: LCS-based order evaluation
- **Efficiency Scoring**: Preference for shorter sequences
- **Success Metrics**: Overall performance tracking

### ✅ Deployment Features

- **Gradio UI**: User-friendly interface
- **FastAPI Backend**: Production-ready REST API
- **Docker Support**: Containerized deployment
- **Hugging Face Spaces**: Direct deployment support
- **CORS Enabled**: Easy integration

---

## 📦 Installation

### Requirements

- Python 3.8+
- pip or conda

### Basic Setup

```bash
# Clone repository
git clone <repository-url>
cd auto-support-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Prepare dataset
python prepare_dataset.py
```

### Check Installation

```bash
python env/environment.py    # Test environment
python graders/grader.py     # Test grader
python gym_wrapper.py        # Test Gymnasium wrapper
```

---

## 🚀 Usage

### 1. Generate Dataset

```bash
python prepare_dataset.py
```

Creates `data/customer_support_rl_dataset.json` with 5800 synthetic samples.

### 2. Train Model

```bash
python train_rl_agent.py
```

Trains PPO agent with:
- 100,000 timesteps
- Medium difficulty
- Parallel vectorized environments
- Automatic checkpointing

**Advanced training:**

```python
from train_rl_agent import CustomerSupportRLTrainer

trainer = CustomerSupportRLTrainer()

# Progressive training
model = trainer.train_on_difficulty_levels(
    timesteps_per_level=30000,
    schedule="easy_to_hard"
)
```

### 3. Run Inference

```bash
python run_auto_agent.py
```

Tests trained model on sample tickets.

**Programmatic usage:**

```python
from run_auto_agent import AutoAgent

agent = AutoAgent(
    model_path="models/customer_support_ppo_final",
    difficulty="medium"
)

# Single prediction
result = agent.predict_action_sequence(
    ticket_text="I received a damaged product. Can I get a refund?",
    ground_truth_sequence=["classify_issue", "approve_refund"]
)

print(f"Predicted: {result['predicted_sequence']}")
print(f"Reward: {result['total_reward']}")
print(f"Grade: {result['grade_result']['final_score']}")
```

### 4. Launch Web UI

```bash
python ui.py
```

Opens Gradio interface at `http://localhost:7860`

Features:
- Single ticket processing
- Batch ticket evaluation
- Real-time statistics
- Debug mode

### 5. Start API Server

```bash
python server.py
```

FastAPI server runs at `http://localhost:8000`

**API endpoints:**

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I want a refund",
    "ticket_id": "ticket_001"
  }'

# Batch predictions
curl -X POST http://localhost:8000/predict-batch \
  -H "Content-Type: application/json" \
  -d '{...}'

# Statistics
curl http://localhost:8000/statistics

# Interactive API docs
http://localhost:8000/docs
```

---

## 📊 Dataset

### Structure

```json
{
  "id": "ticket_001",
  "text": "I received a damaged product. Can I get a refund?",
  "category": "damaged_product",
  "correct_sequence": ["classify_issue", "approve_refund"],
  "difficulty": "easy",
  "sentiment": "negative",
  "priority": "high"
}
```

### Categories

- **damaged_product**: Defective items
- **wrong_item**: Incorrect order fulfillment
- **billing_issue**: Charging problems
- **inquiry**: General questions
- **quality_issue**: Poor product quality
- **delivery_issue**: Shipping problems
- **account_issue**: Account management
- **return_request**: Return/refund requests
- **feedback**: Comments/suggestions

### Statistics

- **Total samples**: 5,800
- **Easy**: ~1,900 single-step tasks
- **Medium**: ~2,000 two-step sequences
- **Hard**: ~1,900 multi-step reasoning

---

## 🎮 Action Space

### Available Actions

| Action | Index | Hidden | Description |
|--------|-------|--------|-------------|
| `classify_issue` | 0 | ✓ | Internally classify the issue |
| `request_info` | 1 |  | Ask for more information |
| `approve_refund` | 2 |  | Process refund |
| `deny_request` | 3 |  | Deny the request |
| `escalate` | 4 |  | Escalate to human |

*Hidden actions are processed internally but not shown in UI output*

### Action Sequences

**Easy (1-2 steps):**
- `[approve_refund]`
- `[deny_request]`
- `[escalate]`
- `[classify_issue, approve_refund]`

**Medium (2-3 steps):**
- `[classify_issue, request_info, approve_refund]`
- `[classify_issue, request_info, escalate]`

**Hard (2-4 steps):**
- `[classify_issue, request_info, escalate]`
- Multi-step reasoning requires context analysis

---

## 🏆 Reward Design

### Reward Components

```
Total Reward = 0.40 × Action + 0.25 × Sequence + 0.20 × Order + 0.15 × Efficiency
```

### Action Correctness +2.0
- Predicted action matches ground truth ✓

### Action Incorrectness -2.0
- Predicted action completely wrong ✗

### Sequence Completion +5.0
- Full sequence matches ground truth perfectly

### Sequence Order -1.0
- Action in sequence but wrong order

### Efficiency Bonus +1.0
- Uses minimum steps required

### Efficiency Penalty -0.5
- Extra unnecessary steps

### Example

```
Ground Truth: [classify_issue, approve_refund]

Prediction: [classify_issue, approve_refund]
Reward: +5.0 (perfect match)

Prediction: [approve_refund, classify_issue]
Reward: -1.0 (wrong order)

Prediction: [classify_issue, request_info, approve_refund]
Reward: -0.5 (extra steps)
```

---

## 📈 Training

### Training Process

```bash
python train_rl_agent.py
```

### Configuration

```python
trainer.train(
    total_timesteps=100000,
    difficulty="medium",
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    use_vectorized=True,
    num_envs=4
)
```

### Monitoring

Training logs and checkpoints are saved to:
- `logs/tensorboard/` - Tensorboard metrics
- `models/` - Model checkpoints
- `logs/monitor/` - Episode statistics

### Evaluation

```bash
from train_rl_agent import CustomerSupportRLTrainer

trainer = CustomerSupportRLTrainer()
stats = trainer.evaluate(
    model_path="models/customer_support_ppo_final",
    num_episodes=20,
    difficulty="medium"
)
```

---

## 🐳 Deployment

### Docker

```bash
# Build image
docker build -t customer-support-rl:latest .

# Run container
docker run -p 8000:8000 -p 7860:7860 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  customer-support-rl:latest
```

### Hugging Face Spaces

1. Create new Space on Hugging Face
2. Push repository to Space
3. Configure as Python app
4. Spaces auto-builds and deploys

### Environment Variables

```bash
MODEL_PATH=models/customer_support_ppo_final
DATASET_PATH=data/customer_support_rl_dataset.json
API_HOST=0.0.0.0
API_PORT=8000
```

---

## 📡 API Reference

### POST /predict

**Request:**
```json
{
  "text": "I want a refund",
  "ticket_id": "ticket_001",
  "ground_truth_sequence": ["classify_issue", "approve_refund"],
  "difficulty": "medium",
  "debug": false
}
```

**Response:**
```json
{
  "ticket_id": "ticket_001",
  "predicted_sequence": ["approve_refund"],
  "total_reward": 2.5,
  "mean_reward": 1.25,
  "num_steps": 2,
  "success": false,
  "grade_result": {
    "final_score": 0.65,
    "feedback": "Good: Most actions correct, but order could be better"
  }
}
```

### POST /predict-batch

Batch process multiple tickets.

### POST /grade

Grade predicted sequence against ground truth.

### GET /statistics

Get agent performance statistics.

### GET /dataset/stats

Get dataset information.

### GET /config

Get environment configuration.

### See `/docs` for complete API documentation

---

## 🔬 Evaluation Metrics

### Exact Match Score
- 1.0 if sequences identical
- 0.0 otherwise

### Partial Match Score (Jaccard Similarity)
- Intersection / Union of action sets
- Penalizes extra actions

### Sequence Order Score (LCS)
- Longest Common Subsequence / Max Length
- Measures order correctness

### Efficiency Score
- 1.0 if steps ≤ optimal
- Decreases with extra steps

### Success Rate
- Percentage of perfect predictions

### Mean Reward
- Average reward across episodes

---

## 🧪 Testing

```bash
# Test environment
python env/environment.py

# Test grader
python graders/grader.py

# Test gym wrapper
python gym_wrapper.py

# Test auto agent
python run_auto_agent.py

# Run pytest
pytest tests/
```

---

## 📝 Example Workflow

### 1. Prepare Data
```bash
python prepare_dataset.py
```

### 2. Train Model
```bash
python train_rl_agent.py
# Training: 100,000 timesteps
# Checkpoints: Every 2,500 steps
# Evaluation: Every 5,000 steps
```

### 3. Test Inference
```bash
python run_auto_agent.py
```

### 4. Launch UI
```bash
python ui.py
```

### 5. Test via API
```bash
python server.py
# Make requests to http://localhost:8000
```

---

## 🎓 Learning Outcomes

This project demonstrates:

- ✅ OpenENV specification implementation
- ✅ RL training with PPO algorithm
- ✅ Text embeddings for NLP
- ✅ Reward shaping design
- ✅ Production deployment patterns
- ✅ Multi-interface development (UI, API)
- ✅ Batch processing systems
- ✅ Curriculum learning strategies

---

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Commit improvements
4. Push and create Pull Request

---

## 📄 License

MIT License - see LICENSE file for details

---

## 🙋 Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check existing documentation
- Review example notebooks

---

## 🚀 Future Enhancements

- [ ] Support for multiple languages
- [ ] Advanced reward shaping with IRL
- [ ] Safety constraints for sensitive decisions
- [ ] A/B testing framework
- [ ] Explanation/interpretability module
- [ ] Active learning for uncertain cases
- [ ] Integration with real ticketing systems
- [ ] Mobile app interface

---

## 📚 References

- [OpenENV Specification](https://openenv.dev/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
- [Transformers](https://huggingface.co/transformers/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Gradio](https://www.gradio.app/)

---

**Built with ❤️ for customer support automation**
