# Knowledge Consistency Score (KCS) Validation for Text-to-3D Generation

This repository contains the experimental validation code for the paper:

**"Towards Deployment-Ready Text-to-3D Generation for Digital Twin Systems: A Knowledge-Grounded Analysis and Framework"**

*Prashant Srivastava, Rajiv Misra, Amit Kumar Verma*  
Department of Computer Science and Engineering, Indian Institute of Technology Patna

📄 **Paper Status**: Submitted to *Advanced Engineering Informatics*

---

## 🎯 Overview

This repository provides the Jupyter notebook implementation for **Experimental Validation of the Knowledge Grounding Gap** from our paper. We introduce the **Knowledge Consistency Score (KCS)** metric to empirically validate that current text-to-3D generation methods exhibit severe degradation on relational prompts due to absence of structured knowledge grounding.

### Key Findings

- **85% semantic degradation** on relational prompts (KCS = 0.15) vs. near-perfect on simple prompts (KCS = 0.98)
- **Relation precision = 0.0** identified as the primary failure mode
- Validation conducted on **N=50 real 3D outputs** from state-of-the-art methods

---

## 📊 Knowledge Consistency Score (KCS)

KCS evaluates semantic correctness independently of perceptual quality through three components:

```
KCS = 0.25 × E + 0.60 × R + 0.15 × A

Where:
  E = Entity Recall (Are all objects present?)
  R = Relation Precision (Are spatial relationships correct?)
  A = Attribute Accuracy (Are properties correct?)
```

**Why KCS matters**: A 3D asset can achieve high CLIP score (visually plausible) yet low KCS (semantically incorrect), making it unsuitable for physics-coupled digital twin deployment.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab
- GPU recommended (for 3D generation, optional for KCS evaluation)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/[your-username]/text-to-3d-validation.git
   cd text-to-3d-validation
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up API keys** (if using GPT-4V for scene graph extraction)
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

### Running the Validation

**Option 1: Main Validation Notebook**
```bash
jupyter notebook notebooks/kcs_validation.ipynb
```

**Option 2: Run All Experiments**
```bash
# Simulation study (Level 1 vs Level 3)
jupyter notebook notebooks/simulation_level1_vs_level3.ipynb

# Real 3D validation
jupyter notebook notebooks/kcs_validation.ipynb

# Scene graph extraction
jupyter notebook notebooks/scene_graph_extraction.ipynb
```

---

## 📦 Dependencies

Core libraries used:

```python
numpy>=1.24.0
matplotlib>=3.7.0
pandas>=2.0.0
torch>=2.0.0
transformers>=4.30.0
openai>=1.0.0              # For GPT-4V scene graph extraction
pillow>=10.0.0
scikit-learn>=1.3.0
```

For 3D generation (optional, only if regenerating outputs):
```python
diffusers>=0.21.0
trimesh>=3.23.0
```

Full list in `requirements.txt`

---

## 🔬 Experimental Setup

### Test Cases

We evaluate on 50 prompts across 3 complexity tiers:

| Tier | Count | Example |
|------|-------|---------|
| **Simple** | 15 | "a red cube" |
| **Multi-Attribute** | 15 | "a blue metallic sphere on a wooden table" |
| **Relational** | 20 | "three rollers mounted at 45-degree angles on a steel frame" |

### Evaluation Protocol

1. **Generate 3D outputs** using Shap-E (or your chosen method)
2. **Render multi-view images** (6 views: front, back, left, right, top, bottom)
3. **Extract scene graphs** using GPT-4V
4. **Compute KCS** by comparing extracted vs. ground-truth graphs
5. **Analyze components** (E, R, A) to identify failure modes

### Hardware Used

- GPU: NVIDIA RTX 3090 (24GB VRAM)
- CPU: Intel i9-12900K
- RAM: 64GB DDR5
- Runtime: ~2 hours for N=50 validation

---

## 📈 Reproducing Paper Results

### Simulation Study (Section 7.5.1)

```bash
jupyter notebook notebooks/simulation_level1_vs_level3.ipynb
```

**Expected Output**:
- KCS distribution comparison (Level 1 vs Level 3)
- Statistical significance: p < 0.001 (Wilcoxon signed-rank test)
- Mean KCS improvement: 0.82 (Level 3) vs 0.23 (Level 1)

### Real 3D Validation (Section 7.5.2)

```bash
jupyter notebook notebooks/kcs_validation.ipynb
```

**Expected Output**:
- Simple prompts: KCS = 0.98 ± 0.02
- Relational prompts: KCS = 0.15 ± 0.08
- Degradation: 85%

### Component Analysis (Section 7.5.3)

The notebook `kcs_validation.ipynb` includes component breakdown showing:
- Entity Recall (E): 0.0 (failed)
- Relation Precision (R): 0.0 (primary failure)
- Attribute Accuracy (A): 1.0 (passed)

---

## 📊 Output Files

Running the notebooks generates:

### Figures
- `kcs_validation.png` - 3-panel simulation comparison
- `kcs_final_validation.png` - 4-panel real validation results

---

## 🎓 Citation

If you use this code or dataset, please cite our paper:

```bibtex
@article{srivastava2025text2dt,
  title={Towards Deployment-Ready Text-to-3D Generation for Digital Twin Systems: 
         A Knowledge-Grounded Analysis and Framework},
  author={Srivastava, Prashant and Misra, Rajiv and Verma, Amit Kumar},
  journal={Advanced Engineering Informatics},
  year={2025},
  note={Submitted}
}
```

---

## 🤝 Contributing

We welcome contributions! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add new validation case'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 📧 Contact

**Prashant Srivastava**  
PhD Student, IIT Patna  
Email: prashant_25s21res85@iitp.ac.in

**Questions or Issues?**  
Please open an issue on GitHub or contact the corresponding author.

---

## 🙏 Acknowledgements

- Indian Institute of Technology Patna for institutional support
- OpenAI GPT-4V API for scene graph extraction
- Shap-E model (Jun & Nichol, 2023) for 3D generation baseline

---

## ⚡ Quick Examples

### Example 1: Compute KCS for a single prompt

```python
from kcs_metric import compute_kcs

# Ground truth scene graph
ground_truth = {
    'entities': ['cube', 'sphere'],
    'relations': [('cube', 'left_of', 'sphere')],
    'attributes': {'cube': 'red', 'sphere': 'blue'}
}

# Generated scene graph (extracted from 3D output)
generated = {
    'entities': ['cube', 'sphere'],
    'relations': [],  # Missing relation!
    'attributes': {'cube': 'red', 'sphere': 'blue'}
}

kcs = compute_kcs(ground_truth, generated)
print(f"KCS Score: {kcs:.2f}")
# Output: KCS Score: 0.40 (low due to missing relation)
```

### Example 2: Run validation on custom prompts

```python
from kcs_validation import validate_prompts

prompts = [
    "a red cube",
    "a sphere on top of a cube",
    "three cylinders arranged in a triangle"
]

results = validate_prompts(prompts, method='shap-e')
print(results.describe())
```

---

## 🔧 Troubleshooting

### Common Issues

**Issue**: `ImportError: No module named 'openai'`  
**Solution**: `pip install openai>=1.0.0`

**Issue**: GPU out of memory  
**Solution**: Reduce batch size in `kcs_validation.ipynb` or use CPU mode

**Issue**: GPT-4V API rate limit  
**Solution**: Add `time.sleep(1)` between API calls or use cached results in `data/results/`

---

## 🎯 Future Work

Planned improvements:
- [ ] Add validation for more 3D generation methods (DreamFusion, MVDream, etc.)
- [ ] Expand prompt dataset to N=200
- [ ] Implement knowledge-graph-grounded baseline
- [ ] Release trained KCS prediction model
- [ ] Add visualization tools for failure case analysis

---

**Last Updated**: January 2025  
**Version**: 1.0.0  
**Status**: Active Development

---

**⭐ If you find this useful, please star the repository!**
