"""
InvestAI v2 — Agente de Recomendação de Investimentos
PATCH: análise detalhada, corte de gastos, exemplos práticos por produto
"""

import os, json, logging
from datetime import datetime

import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
CSV_PATH   = os.path.join(DATA_DIR, "perfis_investimento.csv")
FEEDBACK   = os.path.join(DATA_DIR, "feedback.csv")
MODEL_PATH = os.path.join(DATA_DIR, "modelo_investai.pkl")

# ─── CATÁLOGO COMPLETO DE PRODUTOS ────────────────────────────────────────────
PRODUTOS = {
    "Tesouro Selic": {
        "tipo": "Renda Fixa — Título Público",
        "rentabilidade": "~11,75% a.a. (Selic atual)",
        "liquidez": "Diária — resgate em D+1 útil",
        "risco": "Mínimo (garantido pelo governo)",
        "ir": "15% a 22,5% regressivo (mín. 2 anos = 15%)",
        "aplicacao_minima": "R$ 30,00",
        "onde": "Tesouro Direto via qualquer corretora (NuInvest, XP, Rico, Inter)",
        "ideal_para": "Reserva de emergência e perfil conservador",
        "exemplo_pratico": [
            "Investindo R$ 500/mês por 12 meses = ~R$ 6.356 brutos (≈ R$ 5.902 líquidos após IR)",
            "Exemplo real: João investe R$ 200/mês. Em 2 anos acumula ~R$ 5.280 líquidos",
            "Comparação: na poupança R$ 500/mês = R$ 6.120 em 12 meses (menos ~R$ 236)"
        ],
        "vantagens": ["Sem risco de calote", "Liquidez diária", "Acessível a partir de R$ 30"],
        "desvantagens": ["IR sobre rendimento", "Rendimento menor que CDB em prazos longos"],
        "projecao_1ano": 11.75,
        "projecao_3anos": 38.5,
    },
    "LCI / LCA": {
        "tipo": "Renda Fixa — Letra de Crédito (Imobiliário / Agronegócio)",
        "rentabilidade": "~10,8% a.a. (isento de IR)",
        "liquidez": "No vencimento (6 a 12 meses — sem liquidez antecipada)",
        "risco": "Muito baixo (garantido pelo FGC até R$ 250 mil)",
        "ir": "ISENTO de Imposto de Renda para pessoa física",
        "aplicacao_minima": "R$ 1.000 (varia por banco)",
        "onde": "Banco Inter, C6 Bank, Nubank, BTG Pactual, Sicoob",
        "ideal_para": "Quem não precisa do dinheiro no curto prazo e quer isenção de IR",
        "exemplo_pratico": [
            "LCI a 95% do CDI (≈ 10,8% a.a.) isento de IR equivale a CDB de ~13,1% a.a. tributado",
            "Investindo R$ 5.000 por 12 meses = R$ 5.540 líquidos (sem desconto de IR)",
            "Exemplo: Maria aplica R$ 2.000 em LCA. Em 1 ano recebe R$ 2.216 — sem pagar IR"
        ],
        "vantagens": ["Isento de IR (enorme vantagem)", "Garantido pelo FGC", "Rentabilidade competitiva"],
        "desvantagens": ["Sem liquidez antes do vencimento", "Aplicação mínima maior"],
        "projecao_1ano": 10.8,
        "projecao_3anos": 35.9,
    },
    "CDB": {
        "tipo": "Renda Fixa — Certificado de Depósito Bancário",
        "rentabilidade": "100% a 115% do CDI (~11,75% a 13,5% a.a.)",
        "liquidez": "Diária (CDB liquidez diária) ou no vencimento",
        "risco": "Baixo (FGC garante até R$ 250 mil por CPF por instituição)",
        "ir": "15% a 22,5% regressivo (acima de 720 dias = 15%)",
        "aplicacao_minima": "R$ 1,00 (Nubank, Inter) a R$ 1.000 (bancos médios)",
        "onde": "Nubank (109% CDI), PicPay, Banco Inter, BTG Pactual, XP",
        "ideal_para": "Perfil moderado que quer liquidez com rendimento acima da poupança",
        "exemplo_pratico": [
            "CDB 110% CDI por 1 ano: R$ 1.000 → R$ 1.109 brutos → R$ 1.087 líquidos (IR 20%)",
            "Nubank CDB diário a 100% CDI: R$ 500/mês por 24 meses ≈ R$ 13.200 líquidos",
            "Comparação: Poupança renderia R$ 12.800 no mesmo período — diferença de R$ 400"
        ],
        "vantagens": ["Alta liquidez (versão diária)", "FGC protege até R$ 250k", "Fácil de contratar no app"],
        "desvantagens": ["IR sobre rendimentos", "Bancos menores pagam mais (avaliar risco)"],
        "projecao_1ano": 12.0,
        "projecao_3anos": 40.5,
    },
    "Tesouro IPCA+": {
        "tipo": "Renda Fixa — Título Público protegido contra inflação",
        "rentabilidade": "IPCA + 6,2% a.a. (~11,1% a.a. com IPCA de ~4,9%)",
        "liquidez": "Diária (venda antecipada com marcação a mercado)",
        "risco": "Baixo (garantido pelo governo, mas preço oscila antes do vencimento)",
        "ir": "15% a 22,5% regressivo",
        "aplicacao_minima": "R$ 30,00",
        "onde": "Tesouro Direto — qualquer corretora habilitada",
        "ideal_para": "Quem quer proteger poder de compra no longo prazo (aposentadoria, casa própria)",
        "exemplo_pratico": [
            "Tesouro IPCA+ 2035: R$ 10.000 hoje valem ~R$ 21.000 reais (poder de compra preservado)",
            "Investindo R$ 300/mês por 10 anos: acumula ~R$ 56.000 protegidos da inflação",
            "Exemplo: R$ 5.000 aplicados no IPCA+ 2029 = ~R$ 8.700 líquidos em 5 anos"
        ],
        "vantagens": ["Protege contra inflação", "Rendimento real garantido", "Excelente para longo prazo"],
        "desvantagens": ["Marcação a mercado pode gerar perda se resgatado antes", "Prazo mínimo recomendado: 2+ anos"],
        "projecao_1ano": 11.1,
        "projecao_3anos": 37.0,
    },
    "Fundos DI / Multimercado": {
        "tipo": "Fundo de Investimento — Renda Fixa / Variável",
        "rentabilidade": "11% a 18% a.a. (depende do fundo e gestora)",
        "liquidez": "D+1 (DI) a D+30 (multimercado)",
        "risco": "Médio (depende da composição do fundo)",
        "ir": "Come-cotas semestral (15% ou 20%) + IR final",
        "aplicacao_minima": "R$ 100 a R$ 5.000",
        "onde": "XP, BTG, Itaú, Bradesco, Kinea, Verde Asset",
        "ideal_para": "Perfil moderado que quer diversificação gerida por especialistas",
        "exemplo_pratico": [
            "Fundo DI do Nubank: R$ 500/mês por 12 meses ≈ R$ 6.300 (rende próximo ao CDI)",
            "Multimercado Kinea Atlas: rentabilidade histórica de ~16% a.a. nos últimos 5 anos",
            "Fundo Verde (BTG): R$ 10.000 em 2019 viraram ~R$ 16.800 em 2024"
        ],
        "vantagens": ["Gestão profissional", "Diversificação automática", "Acesso a estratégias sofisticadas"],
        "desvantagens": ["Taxa de administração (0,5% a 2% a.a.)", "Come-cotas reduz rendimento", "Menor controle"],
        "projecao_1ano": 14.0,
        "projecao_3anos": 48.0,
    },
    "FIIs (Fundos Imobiliários)": {
        "tipo": "Renda Variável — Cotas negociadas na bolsa",
        "rentabilidade": "Dividendos: 8% a 12% a.a. + valorização das cotas",
        "liquidez": "Alta — negociado na bolsa (D+2)",
        "risco": "Médio-Alto (oscila com mercado imobiliário e taxa Selic)",
        "ir": "Dividendos ISENTOS de IR para pessoa física (cota na bolsa tem IR de 20% no ganho de capital)",
        "aplicacao_minima": "Preço de 1 cota (~R$ 80 a R$ 200 por cota)",
        "onde": "B3 via XP, Clear, Rico, Inter Invest, Nubank",
        "ideal_para": "Quem quer renda passiva mensal e tem horizonte de 2+ anos",
        "exemplo_pratico": [
            "MXRF11 (Maxi Renda): cota ~R$ 10, rende ~R$ 0,09/cota/mês = ~10,8% a.a. (isento IR)",
            "HGLG11 (CSHG Logística): R$ 5.000 investidos geram ~R$ 50/mês em dividendos",
            "KNRI11: 100 cotas (~R$ 13.000) pagam ~R$ 100/mês isentos. Em 10 anos + valorização = ~R$ 28.000"
        ],
        "vantagens": ["Renda mensal isenta de IR", "Liquidez na bolsa", "Exposição ao mercado imobiliário sem comprar imóvel"],
        "desvantagens": ["Cota oscila conforme mercado", "Requer conhecimento básico de bolsa", "Risco de vacância"],
        "projecao_1ano": 13.0,
        "projecao_3anos": 44.0,
    },
    "Ações + ETFs": {
        "tipo": "Renda Variável — Bolsa de Valores (B3)",
        "rentabilidade": "Histórico Ibovespa: ~14% a.a. (alta volatilidade anual)",
        "liquidez": "Alta — venda no pregão (D+2 para receber)",
        "risco": "Alto (pode perder parte do capital no curto prazo)",
        "ir": "15% sobre ganho de capital (vendas > R$ 20.000/mês), dividendos isentos",
        "aplicacao_minima": "R$ 1 (ações fracionadas), ETF ~R$ 100",
        "onde": "B3 via XP, Clear, Rico, Inter Invest, Avenue (BDRs e stocks EUA)",
        "ideal_para": "Perfil arrojado com horizonte de 5+ anos e tolerância a oscilações",
        "exemplo_pratico": [
            "BOVA11 (ETF Ibovespa): R$ 500/mês por 10 anos ≈ R$ 130.000 (com CAGR histórico de 14%)",
            "PETR4 + VALE3 + ITUB4: carteira diversificada de blue chips com dividendos de ~6% a.a.",
            "R$ 1.000 na BBAS3 (Banco do Brasil) em jan/2023 = ~R$ 1.890 em dez/2023 (+89%)"
        ],
        "vantagens": ["Maior potencial de retorno no longo prazo", "Participação no crescimento das empresas", "ETFs permitem diversificação barata"],
        "desvantagens": ["Alta volatilidade (pode cair -30% em crises)", "Exige estudo e acompanhamento", "Psicologia difícil em quedas"],
        "projecao_1ano": 14.0,
        "projecao_3anos": 48.0,
    },
}

# ─── MAPA PERFIL → PRODUTOS PRIMÁRIO + SECUNDÁRIOS ────────────────────────────
RECOMENDACAO_MAP = {
    ("conservador", "CLT"): {
        "principal": "Tesouro Selic",
        "secundarios": ["LCI / LCA", "CDB"],
        "carteira": {"Tesouro Selic": 60, "LCI / LCA": 30, "CDB": 10},
    },
    ("conservador", "PJ"): {
        "principal": "LCI / LCA",
        "secundarios": ["Tesouro Selic", "CDB"],
        "carteira": {"LCI / LCA": 60, "Tesouro Selic": 30, "CDB": 10},
    },
    ("moderado", "CLT"): {
        "principal": "CDB",
        "secundarios": ["Tesouro IPCA+", "FIIs (Fundos Imobiliários)"],
        "carteira": {"CDB": 50, "Tesouro IPCA+": 30, "FIIs (Fundos Imobiliários)": 20},
    },
    ("moderado", "PJ"): {
        "principal": "Tesouro IPCA+",
        "secundarios": ["CDB", "Fundos DI / Multimercado"],
        "carteira": {"Tesouro IPCA+": 40, "CDB": 35, "Fundos DI / Multimercado": 25},
    },
    ("arrojado", "CLT"): {
        "principal": "FIIs (Fundos Imobiliários)",
        "secundarios": ["Ações + ETFs", "Fundos DI / Multimercado"],
        "carteira": {"FIIs (Fundos Imobiliários)": 40, "Ações + ETFs": 40, "Fundos DI / Multimercado": 20},
    },
    ("arrojado", "PJ"): {
        "principal": "Ações + ETFs",
        "secundarios": ["FIIs (Fundos Imobiliários)", "Fundos DI / Multimercado"],
        "carteira": {"Ações + ETFs": 50, "FIIs (Fundos Imobiliários)": 30, "Fundos DI / Multimercado": 20},
    },
}

# ─── ANÁLISE DE GASTOS INTELIGENTE ────────────────────────────────────────────
def analisar_gastos(dados: dict) -> dict:
    rm   = dados.get("renda_mensal", 0)
    re   = dados.get("renda_extra", 0)
    gc   = dados.get("gastos_cartao", 0)
    gs   = dados.get("gastos_streaming", 0)
    gco  = dados.get("gastos_contas", 0)
    rt   = rm + re
    gt   = gc + gs + gco
    mg   = rt - gt
    rat  = gt / max(rt, 1)

    # Benchmarks saudáveis (regra 50/30/20 adaptada para BR)
    ideal_cartao   = rt * 0.20   # max 20% em consumo discricionário
    ideal_contas   = rt * 0.35   # max 35% em despesas fixas
    ideal_stream   = rt * 0.03   # max 3% em entretenimento digital
    ideal_investir = rt * 0.20   # mínimo 20% poupando

    alertas   = []
    cortes    = []
    economia  = []
    critico   = rat > 0.85

    # Cartão
    excesso_cartao = gc - ideal_cartao
    if excesso_cartao > 0:
        cortes.append({
            "categoria": "Cartão de Crédito",
            "atual": gc,
            "ideal": round(ideal_cartao, 2),
            "excesso": round(excesso_cartao, 2),
            "dica": "Revise assinaturas e compras por impulso. Prefira débito para gastos variáveis.",
            "urgencia": "alta" if excesso_cartao > rt * 0.10 else "media",
        })

    # Streaming
    excesso_stream = gs - ideal_stream
    if excesso_stream > 0:
        cortes.append({
            "categoria": "Streaming & Assinaturas",
            "atual": gs,
            "ideal": round(ideal_stream, 2),
            "excesso": round(excesso_stream, 2),
            "dica": "Compartilhe planos familiares. Cancele assinaturas que não usa todo mês.",
            "urgencia": "baixa",
        })

    # Contas fixas
    excesso_contas = gco - ideal_contas
    if excesso_contas > 0:
        cortes.append({
            "categoria": "Contas Fixas (luz, água, aluguel)",
            "atual": gco,
            "ideal": round(ideal_contas, 2),
            "excesso": round(excesso_contas, 2),
            "dica": "Renegocie aluguel, troque plano de internet, adote LED e monitore consumo de energia.",
            "urgencia": "alta" if excesso_contas > rt * 0.15 else "media",
        })

    # Situação geral
    if rat >= 0.90:
        alertas.append("🚨 SITUAÇÃO CRÍTICA: mais de 90% da renda vai para gastos. Risco real de endividamento.")
        alertas.append("Prioridade #1: CORTAR GASTOS antes de pensar em investir.")
        alertas.append("Reserve R$ 50–100 no Tesouro Selic como fundo de emergência enquanto reestrutura.")
    elif rat >= 0.75:
        alertas.append("⚠️ Atenção: 75–90% da renda comprometida. Margem muito apertada.")
        alertas.append("Recomendamos cortar pelo menos R$ " + str(round((gt - rt * 0.65), 0)) + " em gastos antes de investir valores maiores.")
    elif rat >= 0.60:
        alertas.append("📊 Situação moderada: gastos controlados, mas há espaço para melhorar.")
    else:
        alertas.append("✅ Situação saudável! Sua margem permite investir com consistência.")

    # Potencial de economia
    total_corte = sum(c["excesso"] for c in cortes)
    if total_corte > 0:
        economia.append(f"Cortando gastos excessivos, você liberaria R$ {round(total_corte, 2):.2f}/mês")
        economia.append(f"Em 12 meses: R$ {round(total_corte * 12, 2):.2f} extras para investir")
        p1 = total_corte * 12 * (1 + 0.115)
        economia.append(f"Se aplicados no Tesouro Selic (12 meses): ~R$ {round(p1, 2):.2f}")

    return {
        "renda_total": round(rt, 2),
        "gastos_total": round(gt, 2),
        "margem": round(mg, 2),
        "ratio": round(rat * 100, 1),
        "critico": critico,
        "alertas": alertas,
        "cortes": cortes,
        "economia": economia,
        "meta_investimento": round(max(mg * 0.30, 50), 2),
        "ideal_investir": round(ideal_investir, 2),
        "atingindo_meta": mg >= ideal_investir,
        "breakdown": {
            "cartao_pct":    round(gc / max(rt, 1) * 100, 1),
            "streaming_pct": round(gs / max(rt, 1) * 100, 1),
            "contas_pct":    round(gco / max(rt, 1) * 100, 1),
            "margem_pct":    round(mg / max(rt, 1) * 100, 1),
        },
    }

# ─── MODELO ML ────────────────────────────────────────────────────────────────
class InvestAIModel:
    def __init__(self):
        self.model       = None
        self.scaler      = StandardScaler()
        self.le_vinculo  = LabelEncoder()
        self.le_perfil   = LabelEncoder()
        self.feature_names = [
            "renda_mensal","gastos_cartao","gastos_streaming",
            "gastos_contas","renda_extra","vinculo_encoded",
            "margem_disponivel","ratio_gastos","ratio_extras",
        ]
        self.accuracy = 0.0

    def _prep(self, df):
        df = df.copy()
        df["vinculo_trabalhista"] = df["vinculo_trabalhista"].str.strip().str.upper().apply(
            lambda x: "CLT" if "CLT" in x else "PJ"
        )
        df["vinculo_encoded"] = self.le_vinculo.transform(df["vinculo_trabalhista"])
        gt = df["gastos_cartao"] + df["gastos_streaming"] + df["gastos_contas"]
        rt = df["renda_mensal"] + df["renda_extra"]
        df["margem_disponivel"] = rt - gt
        df["ratio_gastos"]  = (gt / rt).clip(0, 1)
        df["ratio_extras"]  = (df["renda_extra"] / (df["renda_mensal"] + 1)).clip(0, 2)
        return df[self.feature_names].values

    def treinar(self):
        df = pd.read_csv(CSV_PATH)
        df.dropna(inplace=True); df.drop_duplicates(inplace=True)
        vinculos = df["vinculo_trabalhista"].str.upper().apply(lambda x: "CLT" if "CLT" in x else "PJ")
        self.le_vinculo.fit(["CLT","PJ"])
        self.le_perfil.fit(["conservador","moderado","arrojado"])
        df["vinculo_trabalhista"] = vinculos
        X = self._prep(df)
        y = self.le_perfil.transform(df["perfil_risco"])
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        Xtr = self.scaler.fit_transform(Xtr); Xte = self.scaler.transform(Xte)
        self.model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)
        self.model.fit(Xtr, ytr)
        self.accuracy = accuracy_score(yte, self.model.predict(Xte))
        self._feedbacks()
        with open(MODEL_PATH, "wb") as f: pickle.dump(self, f)
        logger.info(f"Modelo treinado — Acurácia: {self.accuracy:.2%}")

    def _feedbacks(self):
        try:
            fb = pd.read_csv(FEEDBACK)
            fb = fb[fb["perfil_correto"].notna() & (fb["perfil_correto"] != "")]
            if len(fb) < 3: return
            fb["vinculo_trabalhista"] = fb["vinculo"].str.strip().str.upper().apply(lambda x: "CLT" if "CLT" in x else "PJ")
            fb["gastos_streaming"] = fb.get("gastos_streaming", 0)
            X = self._prep(fb); y = self.le_perfil.transform(fb["perfil_correto"])
            self.model.fit(self.scaler.transform(X), y)
        except Exception as e:
            logger.warning(f"Feedbacks: {e}")

    def prever(self, dados):
        df = pd.DataFrame([{
            "renda_mensal": dados.get("renda_mensal",0),
            "gastos_cartao": dados.get("gastos_cartao",0),
            "gastos_streaming": dados.get("gastos_streaming",0),
            "gastos_contas": dados.get("gastos_contas",0),
            "renda_extra": dados.get("renda_extra",0),
            "vinculo_trabalhista": dados.get("vinculo","CLT"),
            "margem_disponivel":0,"ratio_gastos":0,"ratio_extras":0,
        }])
        X = self.scaler.transform(self._prep(df))
        idx = self.model.predict(X)[0]
        perfil = self.le_perfil.inverse_transform([idx])[0]
        proba  = float(self.model.predict_proba(X)[0].max())

        # Regras de negócio
        rt  = dados.get("renda_mensal",0) + dados.get("renda_extra",0)
        gt  = dados.get("gastos_cartao",0) + dados.get("gastos_streaming",0) + dados.get("gastos_contas",0)
        rat = gt / max(rt, 1)
        if rat > 0.85: perfil = "conservador"; proba = min(proba, 0.70)
        elif rat < 0.35 and dados.get("vinculo","") == "PJ": perfil = "arrojado"

        vinculo = "PJ" if "PJ" in str(dados.get("vinculo","")).upper() else "CLT"
        rec = RECOMENDACAO_MAP.get((perfil, vinculo), RECOMENDACAO_MAP[("moderado","CLT")])
        principal = PRODUTOS[rec["principal"]]
        secundarios = [{"nome": n, **PRODUTOS[n]} for n in rec["secundarios"]]
        analise = analisar_gastos(dados)

        return {
            "perfil": perfil,
            "confianca": round(proba * 100, 1),
            "modelo_accuracy": round(self.accuracy * 100, 1),
            "analise": analise,
            "recomendacao": {
                "principal_nome": rec["principal"],
                "principal": principal,
                "secundarios_nomes": rec["secundarios"],
                "secundarios": secundarios,
                "carteira": rec["carteira"],
            },
        }

# ─── SINGLETON ────────────────────────────────────────────────────────────────
ia_model = InvestAIModel()

def get_model():
    global ia_model
    if ia_model.model is None:
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH,"rb") as f: ia_model = pickle.load(f)
        else: ia_model.treinar()
    return ia_model

# ─── ROTAS ────────────────────────────────────────────────────────────────────
@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/recomendar", methods=["POST"])
def recomendar():
    try:
        d = request.get_json()
        return jsonify({"ok": True, "resultado": get_model().prever(d)})
    except Exception as e:
        return jsonify({"ok": False, "erro": str(e)}), 500

@app.route("/api/feedback", methods=["POST"])
def feedback():
    try:
        fb = request.get_json()
        linha = {
            "timestamp": datetime.now().isoformat(),
            "renda_mensal": fb.get("renda_mensal",0),
            "gastos_cartao": fb.get("gastos_cartao",0),
            "gastos_streaming": fb.get("gastos_streaming",0),
            "gastos_contas": fb.get("gastos_contas",0),
            "renda_extra": fb.get("renda_extra",0),
            "vinculo": fb.get("vinculo","CLT"),
            "margem": fb.get("margem",0),
            "perfil_previsto": fb.get("perfil_previsto",""),
            "perfil_correto": fb.get("perfil_correto",""),
            "investimento_recomendado": fb.get("investimento_recomendado",""),
            "investimento_correto": fb.get("investimento_correto",""),
            "feedback_util": fb.get("feedback_util", True),
        }
        df_fb = pd.DataFrame([linha])
        header = not os.path.exists(FEEDBACK) or os.path.getsize(FEEDBACK) == 0
        df_fb.to_csv(FEEDBACK, mode="a", header=header, index=False)
        total = max(0, sum(1 for _ in open(FEEDBACK)) - 1)
        msg = "Feedback salvo."
        if total >= 3 and fb.get("perfil_correto"):
            global ia_model; ia_model = InvestAIModel(); ia_model.treinar()
            msg += f" Modelo re-treinado com {total} feedbacks."
        return jsonify({"ok": True, "mensagem": msg, "total_feedbacks": total})
    except Exception as e:
        return jsonify({"ok": False, "erro": str(e)}), 500

@app.route("/api/status")
def status():
    m = get_model()
    fb = max(0, sum(1 for _ in open(FEEDBACK)) - 1) if os.path.exists(FEEDBACK) else 0
    return jsonify({"modelo_ok": m.model is not None, "acuracia": round(m.accuracy*100,1), "total_feedbacks": fb})

if __name__ == "__main__":
    get_model()
    app.run(debug=True, port=5050)
