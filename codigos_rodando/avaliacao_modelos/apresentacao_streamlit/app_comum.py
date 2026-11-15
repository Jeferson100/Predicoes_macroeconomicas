"""Elementos compartilhados pelas paginas do Streamlit.

Le apenas o que o pipeline novo publica:

- ``artefatos/metrics-<variavel>.json``  — previsao, intervalos e placar;
- ``artefatos/backtest-<variavel>.json`` — previsto vs real por origem movel;
- ``dados/economic_data_brazil.pkl``     — historico.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RAIZ = Path(__file__).resolve().parents[3]
ARTEFATOS = RAIZ / "artefatos"
ICONE = "https://c.files.bbci.co.uk/1356A/production/_125801297_gettyimages-1218757425.jpg"


def metricas(variavel: str) -> dict:
    """Metricas publicadas pelo gate para uma variavel."""
    return json.loads((ARTEFATOS / f"metrics-{variavel}.json").read_text(encoding="utf-8"))


def backtest(variavel: str) -> dict[str, pd.DataFrame]:
    """Previsto vs real por modelo, indexado pela data do valor previsto."""
    bruto = json.loads(
        (ARTEFATOS / f"backtest-{variavel}.json").read_text(encoding="utf-8")
    )
    return {
        modelo: pd.DataFrame(linhas).assign(
            data=lambda tabela: pd.to_datetime(tabela["data"])
        ).set_index("data")
        for modelo, linhas in bruto.items()
    }


def historico(variavel: str) -> pd.Series:
    """Serie historica usada no grafico de contexto."""
    serie = pd.read_pickle(RAIZ / "dados" / "economic_data_brazil.pkl")[variavel].dropna()
    if variavel == "pib":
        serie = serie.resample("QS").median().dropna()
    return serie


def _caixa(titulo: str, valor, cor: str) -> str:
    return f"""
    <div style="background-color:{cor}; padding:20px; margin:10px 0; border-radius:5px;
                font-size:20px; text-align:center; width:100%;">
        <strong>{titulo}</strong>: {valor}
    </div>
    """


def render(variavel: str) -> None:
    """Desenha a pagina de uma variavel."""
    m = metricas(variavel)
    nome = variavel.replace("_", " ").title()
    campeao = m["campeao"]

    st.set_page_config(
        page_title=f"Predicao Macroeconomicas: Variavel {nome}",
        page_icon=ICONE,
        layout="wide",
    )

    st.markdown(
        f"<h1 style='text-align:center;'>Predições Macroeconômicas: "
        f"Variável {nome} para a data {m['data_previsao']}</h1>",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        f"<img src='{ICONE}' style='width:300px; height:auto;'>", unsafe_allow_html=True
    )
    st.sidebar.markdown("---")
    escolhidos = st.sidebar.multiselect(
        "Escolha um dos Modelos:", list(m["placar_mase"]), default=[campeao]
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github)]"
        "(https://github.com/Jeferson100)"
    )

    st.markdown("## Informações da Previsão")
    inferior, superior = m["intervalos"]["95%"]
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            _caixa("Data da Previsão", m["data_previsao"], "#D3D3D3"), unsafe_allow_html=True
        )
    with col2:
        st.markdown(_caixa("Previsão", round(m["previsao"], 2), "#ADD8E6"), unsafe_allow_html=True)
    with col3:
        st.markdown(_caixa("Intervalo Inferior (95%)", inferior, "#90EE90"), unsafe_allow_html=True)
    with col4:
        st.markdown(_caixa("Intervalo Superior (95%)", superior, "#FFB6C1"), unsafe_allow_html=True)

    st.caption(
        f"Modelo campeão: **{campeao}** (MASE {m['mase_campeao']:.2f}). "
        f"Última observação: {m['ultima_observacao']} = {m['ultimo_valor']:.2f}."
    )

    st.subheader(f"Histórico — {nome}")
    serie = historico(variavel)
    figura = go.Figure()
    figura.add_trace(go.Scatter(x=serie.index, y=serie, mode="lines", name="Histórico"))
    figura.update_layout(xaxis_title="Período", yaxis_title=variavel, height=500)
    st.plotly_chart(figura, use_container_width=True)

    st.subheader("Previsto vs Real — origens móveis")
    resultados = backtest(variavel)
    figura = go.Figure()
    referencia = resultados[campeao]
    figura.add_trace(
        go.Scatter(x=referencia.index, y=referencia["real"], mode="lines", name="Real")
    )
    for modelo in escolhidos or [campeao]:
        tabela = resultados[modelo]
        figura.add_trace(
            go.Scatter(x=tabela.index, y=tabela["previsto"], mode="lines", name=modelo)
        )
    figura.update_layout(
        xaxis_title="Data prevista",
        yaxis_title=variavel,
        height=500,
        legend_title="Modelo",
    )
    st.plotly_chart(figura, use_container_width=True)

    st.subheader("Backtest por modelo")
    placar = pd.DataFrame({"MASE": m["placar_mase"], "MAE": m["placar_mae"]})
    placar = placar.sort_values("MASE")
    st.dataframe(
        placar.style.format({"MASE": "{:.3f}", "MAE": "{:.3f}"}),
        use_container_width=True,
    )
