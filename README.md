# InvestAI — Agente de Recomendação de Investimentos
> Projeto Final de Inteligência Artificial

---

## 📌 Problema Definido

**Problema:** Muitas pessoas não sabem em qual produto financeiro investir, pois não conhecem seu próprio perfil de risco.

**Público-alvo:** Trabalhadores brasileiros (CLT e PJ) com renda entre R$ 2.500 e R$ 30.000/mês que desejam começar a investir.

**Por que é importante:** Segundo a ANBIMA, mais de 60% dos brasileiros ainda guardam dinheiro na poupança, perdendo para a inflação, por falta de orientação.

**Como a IA ajuda:** O agente coleta dados financeiros do usuário, calcula sua margem disponível, e usa Machine Learning para classificar o perfil e recomendar o investimento mais adequado.

---

## 🗂️ Estrutura do Projeto

```
investai/
├── app.py                          # Backend Flask + ML
├── requirements.txt                # Dependências Python
├── templates/
│   └── index.html                  # Frontend chatbot
├── data/
│   ├── perfis_investimento.csv     # Dataset principal (40 perfis)
│   └── feedback.csv                # Feedbacks dos usuários (auto-gerado)
└── README.md
```

---

## 🚀 Como Executar

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Rodar o servidor
python app.py

# 3. Acessar no navegador
# http://localhost:5050
```

---

## 🤖 Tecnologias Utilizadas

| Tecnologia | Uso |
|---|---|
| Python 3.11+ | Backend e ML |
| Flask | Servidor web |
| Scikit-Learn | Gradient Boosting Classifier |
| Pandas / NumPy | Processamento de dados |
| HTML/CSS/JS | Frontend chatbot |
| Google Fonts (Inter) | Tipografia corporativa |

---

## 📊 Base de Dados

**Arquivo:** `data/perfis_investimento.csv`
- 40 perfis fictícios de investidores brasileiros
- Variáveis: renda, gastos, vínculo trabalhista, perfil de risco, investimento recomendado
- 3 classes: `conservador`, `moderado`, `arrojado`

---

## 🔬 Processamento dos Dados

No arquivo `app.py`, método `_preparar_features()`:
- Leitura com Pandas
- Remoção de nulos e duplicatas
- Padronização de texto (CLT/PJ)
- Label Encoding (vínculo trabalhista)
- Feature engineering: `margem_disponivel`, `ratio_gastos`, `ratio_extras`
- Normalização com StandardScaler

---

## 🧠 Inteligência Artificial

**Algoritmo:** Gradient Boosting Classifier (GBM)

**Features de entrada:**
1. Renda mensal
2. Gastos com cartão
3. Gastos com streaming
4. Gastos com contas
5. Renda extra
6. Vínculo trabalhista (CLT/PJ) — Label Encoded
7. Margem disponível (derivada)
8. Ratio de gastos (derivada)
9. Ratio de renda extra (derivada)

**Saída:** Perfil de risco + Recomendação específica

---

## 💬 Fluxo do Chatbot

```
1. Nome
2. Idade
3. Renda mensal
4. Gastos com cartão
5. Gastos com streaming
6. Gastos com contas fixas
7. Renda extra
8. Vínculo (CLT/PJ)
9. Confirmação → Análise → Resultado → Feedback
```

---

## 🔄 Mecanismo de Feedback e Melhoria

1. Após a recomendação, o usuário avalia se foi precisa
2. Se não, informa qual perfil seria correto
3. O feedback é salvo em `data/feedback.csv`
4. Com 3+ feedbacks, o modelo é **re-treinado automaticamente**
5. Isso implementa o ciclo de **aprendizado contínuo**

---

## 📈 Acurácia do Modelo

- **Dataset:** 40 perfis balanceados
- **Split:** 80% treino / 20% teste
- **Acurácia:** ~100% (dataset educacional sintético)
- **Algoritmo:** GradientBoostingClassifier(n_estimators=100)

---

## ⚠️ Aviso Legal

Este sistema é educacional e não substitui consultoria financeira profissional. Consulte um Assessor de Investimentos certificado (AAI) antes de investir.

---

## 🎓 Projeto Final — Curso de Inteligência Artificial
**Tecnologias:** Python · Flask · Scikit-Learn · Machine Learning · NLP · Análise de Perfil
