AML – AI-Powered Anti-Money Laundering Detection

This repository provides an AI-based framework for detecting Anti-Money Laundering (AML) risks using risk attributes such as RRR, POI, and SAR. It includes a modular verification toolkit designed to evaluate AML signals, automate testing, and support scalable model integration.

🚀 Features

AI-Driven AML Detection
Utilizes machine learning methods to identify suspicious behavior patterns.

Risk Attribute Evaluation
Support for common financial-crime indicators including

RRR (Risk Rating Review)

POI (Person of Interest)

SAR (Suspicious Activity Report)

Verification Toolkit
Located in the /verification directory.
Designed for validating AML attributes, automated testing, and rule/model consistency checks.

Modular Python Project
Easily extendable for additional AML rules, data sources, or model improvements.

📁 Repository Structure
AML/
│
├── verification/            # AML AI verification toolkit
│   ├── ...                  # Scripts/tests for attribute evaluation
│
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
└── .gitignore
🧠 How It Works

Data Processing
Transactional or customer-level attributes are ingested and normalized.

Risk Scoring Model
AI/ML algorithms analyze behavioral and contextual indicators.

Attribute Evaluation
The verification toolkit applies attribute-based rules such as RRR, POI, SAR, and flags high-risk patterns.

Flag Generation
The system outputs AML flags for further analyst investigation or downstream systems.

🧪 Verification Toolkit

The verification module includes:

Automated attribute validation rules

BDD-style testing patterns

Scripts for reproducing AML evaluation runs

AI-assisted checks for risk consistency

This toolkit ensures your AML detection model meets compliance, accuracy, and reliability standards before deployment.

🛠️ Installation
git clone https://github.com/AML-AWS-AI/AML.git
cd AML
pip install -r requirements.txt
▶️ Usage Example
from verification import aml_verifier

result = aml_verifier.evaluate({
    "RRR": 0.82,
    "POI": True,
    "SAR": 0.35
})

print(result)
📌 Roadmap




🤝 Contributing

Pull requests are welcome!
For major changes, please open an issue first to discuss your ideas.

📄 License

This project is currently released without a license.
Add your preferred open-source license if needed.

📧 Contact

For collaborations or questions, reach out via GitHub issues or project maintainers.
