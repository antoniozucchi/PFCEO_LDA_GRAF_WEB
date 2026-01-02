import io
from datetime import datetime, timedelta

import chardet
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from reliability.Fitters import Fit_Weibull_2P


# =========================
# Config Streamlit
# =========================
st.set_page_config(page_title="Confiabilidade - Weibull (AGAN/ABAO/REPARO)", layout="wide")


# =========================
# Cores Petrobras (iguais às suas)
# =========================
def carregar_cores_petrobras():
    return {
        "verde": "#008542",
        "amarelo": "#FDC82F",
        "laranja": "#ED8B00",
        "vermelho": "#FF0000",
        "cinza": "#75787B",
        "branco": "#FFFFFF",
        "azul": "#006298",
    }


CORES = carregar_cores_petrobras()


# =========================
# Leitura do CSV via upload
# =========================
@st.cache_data(show_spinner=False)
def carregar_dados_upload(uploaded_file, sep="\t"):
    raw = uploaded_file.read()
    enc = chardet.detect(raw).get("encoding") or "utf-8"
    text = raw.decode(enc, errors="replace")
    df = pd.read_csv(io.StringIO(text), sep=sep)
    return df, enc


# =========================
# Regras de limpeza e classificação (mesma lógica, só parametrizada)
# =========================
def limpar_dados(df, col_equip, col_data, col_para):
    df_limpo = df.copy()
    df_limpo[col_data] = pd.to_datetime(df_limpo[col_data], dayfirst=True, errors="coerce")
    df_limpo = df_limpo.dropna(subset=[col_data]).sort_values([col_equip, col_data]).reset_index(drop=True)

    # status válidos: 'Indisponível' ou começa com 'Disp'
    mask_status_valido = (df_limpo[col_para] == "Indisponível") | (df_limpo[col_para].astype(str).str[:4] == "Disp")
    df_limpo = df_limpo[mask_status_valido].reset_index(drop=True)

    # remover duplicatas consecutivas de PARA por equipamento
    out = []
    for equipamento, g in df_limpo.groupby(col_equip):
        g = g.sort_values(col_data).reset_index(drop=True)
        keep = [True]
        for i in range(1, len(g)):
            keep.append(g.loc[i, col_para] != g.loc[i - 1, col_para])
        out.append(g[keep])

    df_final = pd.concat(out, ignore_index=True) if out else df_limpo.iloc[0:0]
    return df_final.sort_values([col_equip, col_data]).reset_index(drop=True)


def classificar_status_dados_limpos(df, col_equip, col_data, col_para, col_class):
    df_res = df.copy()
    df_res[col_class] = ""

    for equipamento, g in df_res.groupby(col_equip):
        g = g.sort_values(col_data)
        idxs = g.index.tolist()

        for i, idx in enumerate(idxs):
            status = str(df_res.at[idx, col_para])

            if i == 0:
                df_res.at[idx, col_class] = "Falha" if status == "Indisponível" else "Pronto"
                continue

            prev_idx = idxs[i - 1]
            prev_status = str(df_res.at[prev_idx, col_para])

            if status == "Indisponível" and prev_status[:4] == "Disp":
                df_res.at[idx, col_class] = "Falha"
            elif status[:4] == "Disp" and prev_status == "Indisponível":
                df_res.at[idx, col_class] = "Pronto"
            else:
                df_res.at[idx, col_class] = "Manteve"

    return df_res


# =========================
# Gráfico de disponibilidade (adaptado p/ retornar figure)
# =========================
def traca_grafico_disponibilidade(df_pontos, col_plat, col_equip, col_data, col_de, col_para, nome_plat, funcao_sel):
    df_equipamentos = (
        df_pontos[[col_plat, col_equip]]
        .drop_duplicates()
        .sort_values([col_plat, col_equip], ascending=[False, False])
    )
    equipamentos = df_equipamentos[col_equip].tolist()
    equipamento_map = {e: i for i, e in enumerate(equipamentos)}

    fig, ax = plt.subplots(figsize=(14, 7))
    data_agora = pd.Timestamp.now().floor("D")

    for equipamento in equipamentos:
        equip_data = df_pontos[df_pontos[col_equip] == equipamento].sort_values(col_data)
        y_val = equipamento_map[equipamento]
        data_inicio_disp = None

        for _, row in equip_data.iterrows():
            data_corrente = row[col_data]
            status_de = row.get(col_de, "Indefinido")
            status_para = row[col_para]

            # mesmos símbolos/cores do seu código (resumo)
            if (pd.isna(status_de) or status_de == "Indefinido") and status_para == "Indisponível":
                ax.plot(data_corrente, y_val, marker="o", color=CORES["vermelho"], markersize=9)
                ax.plot(data_corrente, y_val, marker="x", color=CORES["branco"], markersize=7, markeredgewidth=2)
                if data_inicio_disp is not None:
                    ax.plot([data_inicio_disp, data_corrente], [y_val, y_val], color=CORES["verde"], linewidth=2)
                data_inicio_disp = None
                continue

            if status_para in ["Disponível", "Disponível com Restrição"]:
                if data_inicio_disp is not None:
                    ax.plot([data_inicio_disp, data_corrente], [y_val, y_val], color=CORES["verde"], linewidth=2)
                data_inicio_disp = data_corrente

            # marcador básico
            if status_para == "Indisponível":
                ax.plot(data_corrente, y_val, marker="x", color=CORES["vermelho"], markersize=9)
                data_inicio_disp = None
            elif status_para == "Disponível":
                ax.plot(data_corrente, y_val, marker="o", color=CORES["verde"], markersize=9, markerfacecolor="none")
            else:  # Disponível com Restrição
                ax.plot(data_corrente, y_val, marker="v", color=CORES["amarelo"], markersize=9, markerfacecolor="none")

        if data_inicio_disp is not None:
            ax.plot([data_inicio_disp, data_agora], [y_val, y_val], color=CORES["verde"], linewidth=2)
            ax.plot(data_agora, y_val, marker=">", color=CORES["verde"], markersize=9)

    ax.set_yticks(range(len(equipamentos)))
    ax.set_yticklabels(equipamentos)
    ax.set_title(f"Disponibilidade por Equipamento - {nome_plat} | {funcao_sel}")
    ax.set_ylabel("Equipamento")

    date_min = df_pontos[col_data].min() - timedelta(days=30)
    date_max = max(data_agora, df_pontos[col_data].max()) + timedelta(days=30)
    ax.set_xlim(date_min, date_max)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    fig.autofmt_xdate()
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    return fig


# =========================
# Computar tempos p/ Weibull (AGAN/ABAO/REPARO)
# =========================
def computar_tempos_para_weibull(dados_falha, col_equip, col_data, col_class, tipo, data_agora):
    tipo = tipo.upper()
    tempos_evento = []
    censuras = []

    for equipamento, g in dados_falha.groupby(col_equip):
        g = g.sort_values(col_data).reset_index(drop=True)

        # acha primeiro Pronto
        primeiro_pronto = g.index[g[col_class] == "Pronto"]
        if len(primeiro_pronto) == 0:
            continue
        start_idx = int(primeiro_pronto[0])
        data_inicio = g.loc[start_idx, col_data]

        if tipo == "AGAN":
            ultima_data_pronto = data_inicio
            for i in range(start_idx + 1, len(g)):
                stt = g.loc[i, col_class]
                dt = g.loc[i, col_data]
                if stt == "Falha":
                    ttf = (dt - ultima_data_pronto).total_seconds() / 86400
                    tempos_evento.append(ttf)
                elif stt == "Pronto":
                    ultima_data_pronto = dt

            if g.loc[len(g) - 1, col_class] == "Pronto":
                censuras.append((data_agora - ultima_data_pronto).total_seconds() / 86400)

        elif tipo == "ABAO":
            tempo_acum = 0.0
            ultima_data_pronto = data_inicio
            for i in range(start_idx + 1, len(g)):
                stt = g.loc[i, col_class]
                dt = g.loc[i, col_data]
                if stt == "Falha":
                    tempo_op = (dt - ultima_data_pronto).total_seconds() / 86400
                    tempo_acum += tempo_op
                    tempos_evento.append(tempo_acum)
                elif stt == "Pronto":
                    ultima_data_pronto = dt

            if g.loc[len(g) - 1, col_class] == "Pronto":
                tempo_op_atual = (data_agora - ultima_data_pronto).total_seconds() / 86400
                censuras.append(tempo_acum + tempo_op_atual)

        elif tipo == "REPARO":
            for i in range(len(g) - 1):
                if g.loc[i, col_class] == "Falha" and g.loc[i + 1, col_class] == "Pronto":
                    ttr = (g.loc[i + 1, col_data] - g.loc[i, col_data]).total_seconds() / 86400
                    tempos_evento.append(ttr)

            if g.loc[len(g) - 1, col_class] == "Falha":
                censuras.append((data_agora - g.loc[len(g) - 1, col_data]).total_seconds() / 86400)

    return tempos_evento, censuras


def ajustar_weibull_2p(tempos_evento, censuras, cor):
    if len(tempos_evento) + len(censuras) < 2:
        return None

    plt.figure(figsize=(10, 7))
    Fit_Weibull_2P(
        failures=tempos_evento if tempos_evento else None,
        right_censored=censuras if censuras else None,
        show_probability_plot=True,
        color=cor,
    )
    fig = plt.gcf()
    return fig


# =========================
# UI
# =========================
st.title("📈 Confiabilidade (Disponibilidade + Weibull AGAN/ABAO/REPARO)")

with st.sidebar:
    st.header("Entrada")
    uploaded = st.file_uploader("Faça upload do arquivo (.csv/.txt)", type=["csv", "txt"])
    sep = st.selectbox("Separador", options=["\\t (tab)", ",", ";"], index=0)
    sep_value = "\t" if sep.startswith("\\t") else sep

    st.divider()
    st.header("Colunas (ajuste se necessário)")
    col_plat = st.text_input("Plataforma", "Plataforma")
    col_func = st.text_input("Função", "Funcao")
    col_equip = st.text_input("Equipamento", "Equipamento")
    col_data = st.text_input("Data", "Data de Definição")
    col_de = st.text_input("DE Status", "DE Status")
    col_para = st.text_input("PARA Status", "PARA Status")
    col_class = st.text_input("Classificação (nova)", "Classificação")

    st.divider()
    proprias_txt = st.text_input("Plataformas 'Próprias' (separadas por vírgula)", "P-74,P-75,P-76,P-77")
    proprias = [p.strip() for p in proprias_txt.split(",") if p.strip()]

if not uploaded:
    st.info("Envie o arquivo na lateral para começar.")
    st.stop()

df, enc = carregar_dados_upload(uploaded, sep=sep_value)

# validação básica de colunas
cols_needed = [col_plat, col_func, col_equip, col_data, col_para]
missing = [c for c in cols_needed if c not in df.columns]
if missing:
    st.error(f"Colunas não encontradas no arquivo: {missing}")
    st.write("Colunas do arquivo:", list(df.columns))
    st.stop()

# converter datas já aqui
df[col_data] = pd.to_datetime(df[col_data], dayfirst=True, errors="coerce")

st.caption(f"Encoding detectado: {enc} | Registros: {len(df):,}")
st.dataframe(df.head(20), use_container_width=True)

# seleção plataforma/função (sem input())
plataformas = sorted(df[col_plat].dropna().unique().tolist())
plataformas_menu = ["Próprias"] + plataformas

c1, c2, c3 = st.columns([1.2, 1.2, 1])
with c1:
    nome_plat = st.selectbox("Plataforma", plataformas_menu, index=0)
with c2:
    plataformas_sel = proprias if nome_plat == "Próprias" else [nome_plat]
    funcoes = sorted(df[df[col_plat].isin(plataformas_sel)][col_func].dropna().unique().tolist())
    funcao_sel = st.selectbox("Função", funcoes, index=0 if funcoes else 0)
with c3:
    executar = st.button("▶️ Executar análise", type="primary", use_container_width=True)

if not executar:
    st.stop()

with st.spinner("Processando..."):
    df_sel = df[(df[col_plat].isin(plataformas_sel)) & (df[col_func] == funcao_sel)].copy()
    if df_sel.empty:
        st.error("Nenhum dado encontrado com os filtros escolhidos.")
        st.stop()

    df_limpo = limpar_dados(df_sel, col_equip, col_data, col_para)
    df_class = classificar_status_dados_limpos(df_limpo, col_equip, col_data, col_para, col_class)

    df_pontos = df_class.sort_values([col_equip, col_data]).reset_index(drop=True)
    df_linhas = df_pontos[df_pontos[col_class].isin(["Falha", "Pronto"])].copy()
    data_agora = datetime.now()

tabs = st.tabs(["📌 Resultado", "📊 Disponibilidade", "📈 Weibull", "🧭 Condicional"])

with tabs[0]:
    st.subheader("Tabela final (pontos)")
    st.dataframe(df_pontos[[col_data, col_plat, col_equip, col_para, col_class]].head(200), use_container_width=True)
    st.subheader("Tabela LDA (linhas: Falha/Pronto)")
    st.dataframe(df_linhas[[col_data, col_plat, col_equip, col_para, col_class]].head(200), use_container_width=True)

with tabs[1]:
    st.subheader("Gráfico de disponibilidade")
    fig_disp = traca_grafico_disponibilidade(
        df_pontos=df_pontos,
        col_plat=col_plat,
        col_equip=col_equip,
        col_data=col_data,
        col_de=col_de,
        col_para=col_para,
        nome_plat=nome_plat,
        funcao_sel=funcao_sel,
    )
    st.pyplot(fig_disp, use_container_width=True)

with tabs[2]:
    st.subheader("Ajuste Weibull (AGAN / ABAO / REPARO)")
    tipos = st.multiselect("Quais análises rodar?", ["AGAN", "ABAO", "REPARO"], default=["AGAN", "ABAO", "REPARO"])
    resultados = {}

    for tipo in tipos:
        st.markdown(f"### {tipo}")
        tempos, cens = computar_tempos_para_weibull(df_linhas, col_equip, col_data, col_class, tipo, data_agora)
        st.write(f"Eventos: {len(tempos)} | Censuras (direita): {len(cens)}")

        cor = CORES["verde"] if tipo == "AGAN" else (CORES["azul"] if tipo == "ABAO" else CORES["laranja"])
        fig = ajustar_weibull_2p(tempos, cens, cor)

        if fig is None:
            st.warning("Dados insuficientes para ajuste (mínimo 2 observações somando eventos+censuras).")
            continue

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        resultados[tipo] = {"eventos": len(tempos), "censuras": len(cens)}

    if resultados:
        st.markdown("### Resumo")
        st.dataframe(pd.DataFrame(resultados).T, use_container_width=True)

with tabs[3]:
    st.subheader("Confiabilidade condicional (simples)")
    st.caption("Aqui eu deixei uma versão enxuta: calcula tempos AGAN/ABAO atuais por equipamento para apoiar priorização.")

    # calcula “idade atual” por equipamento (baseado no df_linhas e col_class)
    rows = []
    for equip, g in df_linhas.groupby(col_equip):
        g = g.sort_values(col_data).reset_index(drop=True)
        if g.empty:
            continue

        ultimo_status = g.loc[len(g) - 1, col_class]
        ultima_data = g.loc[len(g) - 1, col_data]

        # acha último Pronto
        pronto_idxs = g.index[g[col_class] == "Pronto"]
        if len(pronto_idxs) == 0:
            continue
        ultimo_pronto_idx = int(pronto_idxs.max())
        ultima_data_pronto = g.loc[ultimo_pronto_idx, col_data]

        tempo_desde_ultimo_reparo = (data_agora - ultima_data_pronto).total_seconds() / 86400

        # tempo acumulado ABAO (somando janelas Pronto->Falha)
        tempo_acum = 0.0
        ultima_data_pronto_tmp = g.loc[int(pronto_idxs.min()), col_data]
        for i in range(int(pronto_idxs.min()) + 1, len(g)):
            if g.loc[i, col_class] == "Falha":
                tempo_acum += (g.loc[i, col_data] - ultima_data_pronto_tmp).total_seconds() / 86400
            elif g.loc[i, col_class] == "Pronto":
                ultima_data_pronto_tmp = g.loc[i, col_data]
        if ultimo_status == "Pronto":
            tempo_acum += (data_agora - ultima_data_pronto_tmp).total_seconds() / 86400

        rows.append({
            "Equipamento": equip,
            "Último status": ultimo_status,
            "Dias desde último reparo (AGAN)": round(tempo_desde_ultimo_reparo, 1),
            "Operação acumulada (ABAO)": round(tempo_acum, 1),
            "Última data": ultima_data,
        })

    df_cond = pd.DataFrame(rows).sort_values(["Último status", "Dias desde último reparo (AGAN)"], ascending=[True, False])
    st.dataframe(df_cond, use_container_width=True)

    st.download_button(
        "⬇️ Baixar tabela condicional (CSV)",
        data=df_cond.to_csv(index=False).encode("utf-8"),
        file_name=f"condicional_{nome_plat}_{funcao_sel}.csv",
        mime="text/csv",
        use_container_width=True,
    )
