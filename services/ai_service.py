import os
import re
import time
import random
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY, LLM_MODEL, LLM_TEMPERATURE

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

MAX_CHARS_DOCUMENTO_ALUNO = 80000

def extrair_texto_conteudo(conteudo) -> str:
    """Garante a conversão segura de qualquer formato retornado pelo LLM (str, list, dict, AIMessageChunk) em texto string."""
    if conteudo is None:
        return ""
    if isinstance(conteudo, str):
        return conteudo
    if isinstance(conteudo, list):
        partes = []
        for item in conteudo:
            if isinstance(item, str):
                partes.append(item)
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("content") or item.get("thought") or ""
                partes.append(str(txt))
            elif hasattr(item, "text"):
                partes.append(str(item.text))
            elif hasattr(item, "content"):
                partes.append(extrair_texto_conteudo(item.content))
            else:
                partes.append(str(item))
        return "".join(partes)
    if isinstance(conteudo, dict):
        txt = conteudo.get("text") or conteudo.get("content") or ""
        return str(txt) if txt else str(conteudo)
    if hasattr(conteudo, "content"):
        return extrair_texto_conteudo(conteudo.content)
    return str(conteudo)

def separar_pergunta_e_opcoes(texto_mensagem) -> tuple[str, list[str]]:
    """Separa o texto introdutório da pergunta das opções numeradas (1 a 4), preservando integralmente o texto."""
    texto_str = extrair_texto_conteudo(texto_mensagem)
    if not texto_str:
        return "", []
    
    linhas = texto_str.strip().split('\n')
    linhas_pergunta = []
    opcoes = []
    
    for linha in linhas:
        linha_strip = linha.strip()
        if not linha_strip:
            if not opcoes:
                linhas_pergunta.append(linha)
            continue
            
        # Trata linhas com negrito externo total (ex: **1. Opção**)
        linha_processar = linha_strip
        if linha_processar.startswith("**") and linha_processar.endswith("**") and len(linha_processar) > 4:
            linha_processar = linha_processar[2:-2].strip()
            
        match = re.match(r'^[1-4][\.\)\-\:]\s*(.+)$', linha_processar)
        if match:
            opcao_texto = match.group(1).strip()
            if opcao_texto:
                opcoes.append(opcao_texto)
        else:
            if not opcoes:  # Todas as linhas antes de começar a listagem de opções
                linhas_pergunta.append(linha)
            elif linha_strip and not re.match(r'^(Observação|Nota|Escolha|Selecione|Ou digite)', linha_strip, re.I):
                # Linha de continuação da opção anterior caso o modelo quebre a linha
                opcoes[-1] = f"{opcoes[-1]} {linha_strip}"
                
    pergunta_limpa = "\n".join(linhas_pergunta).strip()
    return pergunta_limpa, opcoes

def extrair_opcoes_da_pergunta(texto_mensagem) -> list[str]:
    """Retorna apenas as opções numeradas extraídas da mensagem."""
    _, opcoes = separar_pergunta_e_opcoes(texto_mensagem)
    return opcoes

TITULOS_OFICIAIS_ABNT = {
    'lakatos': 'LAKATOS, Eva Maria & MARCONI, Marina de Andrade — Fundamentos de Metodologia Científica (Atlas)',
    'prodanov': 'PRODANOV, Cleber Cristiano & FREITAS, Ernani Cesar de — Metodologia do Trabalho Científico: Métodos e Técnicas da Pesquisa e do Trabalho Acadêmico (Feevale)',
    'wazlawick_livro': 'WAZLAWICK, Raul Sidnei — Metodologia de Pesquisa para Ciência da Computação (Elsevier / Campus)',
    'wazlawick_artigo': 'WAZLAWICK, Raul Sidnei — Uma Reflexão sobre a Pesquisa em Ciência da Computação (Revista Eletrônica de Sistemas de Informação / FSMA)',
    'thesis_projects': 'BERNDTSSON, Mikael et al. — Thesis Projects: A Guide for Students in Computer Science and Information Systems (Springer)',
    'writing_computer_science': 'DUGAN JR., Robert F. & POLANSKI, Virginia G. — Writing for Computer Science: A Taxonomy of Writing Tasks and General Advice (JCSC)',
    'getting_phd': 'CHURCHILL, Harriet & SANDERS, Teela — Getting Your PhD: A Practical Insider\'s Guide (SAGE Publications)',
    'traina': 'TRAINA, Agma J. M. & TRAINA JR., Caetano — Como Fazer Pesquisa Bibliográfica (SBC Horizontes / USP)',
    'koller_manual': 'KOLLER, Silvia H., COUTO, Maria Clara P. de & HOHENDORFF, Jean von — Manual de Produção Científica (Artmed)',
    'sampaio_ebook': 'SAMPAIO, Maria I. C., SABADINI, Aparecida A. Z. P. & KOLLER, Silvia H. — Produção Científica: Um Guia Prático (IP-USP / AGUIA)',
    'silva_menezes': 'SILVA, Edna Lúcia da & MENEZES, Estera Muszkat — Metodologia da Pesquisa e Elaboração de Dissertação (UFSC / PPGEP)',
    'siena': 'SIENA, Osmar — Metodologia da Pesquisa Científica: Elementos para Elaboração e Apresentação de Trabalhos Acadêmicos (UNIR / GEPES)',
    'cassandra': 'SILVA, Cassandra Ribeiro de Oliveira e — Metodologia e Organização do Projeto de Pesquisa (CEFET-CE)',
    'liberato': 'SOUZA, Dalva Inês de et al. — Manual de Orientações para Projetos de Pesquisa (Fundação Liberato)',
    'alecrim': 'ALECRIM, Cecília G. M. et al. — Metodologia da Pesquisa e da Produção Científica (Brasília)',
    'engenharia': 'SALIM, Maria Aparecida Sanches et al. — Metodologia de Pesquisa em Engenharia e Ciências Exatas',
    'seminarios': 'SCORSOLINI-COMIN, Fabio — Seminários: Como Planejar e Apresentar (EERP-USP)',
    'aplicom': 'EVANGELISTA, Raquel et al. — Agentes Inteligentes e Curadoria da Pesquisa Acadêmica (UERJ / Aplicom 2025)',
    'prompts': 'Guia Prático — Prompts para Pesquisa Acadêmica com Inteligência Artificial',
    'caderno_estudos': 'Caderno de Estudos — Metodologia do Trabalho Científico: Iniciação à Pesquisa'
}

def formatar_nome_fonte(fonte_str: str) -> str:
    """Converte identificadores de arquivos brutos em referências canônicas e autores ABNT das 20 obras canônicas (21 arquivos PDF) de pesquisa."""
    if not fonte_str:
        return "Manual de Metodologia Científica"
    nome = os.path.basename(fonte_str).strip()
    nome_norm = re.sub(r'^\++', '', nome)
    nome_norm = re.sub(r'\.(txt|pdf)$', '', nome_norm, flags=re.I).lower().strip()
    
    if 'lakatos' in nome_norm or 'marconi' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['lakatos']
    if 'prodanov' in nome_norm or 'cap 4' in nome_norm or 'ver apenas cap 4' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['prodanov']
    if 'cienciadacomputacao' in nome_norm or 'tcc1' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['wazlawick_livro']
    if 'reflex' in nome_norm and 'pesquisa' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['wazlawick_artigo']
    if 'thesis projects' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['thesis_projects']
    if 'writing for computer science' in nome_norm or 'taxonomy' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['writing_computer_science']
    if 'getting your phd' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['getting_phd']
    if 'pesquisa bibliogr' in nome_norm or 'traina' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['traina']
    if 'ebook_producao' in nome_norm or 'ipusp' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['sampaio_ebook']
    if 'manual de produ' in nome_norm or 'koller' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['koller_manual']
    if 'teses_e_dissertacoes' in nome_norm or 'dissertacao' in nome_norm or 'disserta' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['silva_menezes']
    if 'prolixo' in nome_norm or 'siena' in nome_norm or 'trabalhoacademicoatual' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['siena']
    if 'bom resumo' in nome_norm or 'cassandra' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['cassandra']
    if 'pergunta de pesquisa' in nome_norm or 'orientacoes_para_projetos' in nome_norm or 'liberato' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['liberato']
    if 'mod_metodologia' in nome_norm or 'alecrim' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['alecrim']
    if 'engenharia' in nome_norm or 'cinent' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['engenharia']
    if 'seminarios' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['seminarios']
    if 'aplicom' in nome_norm or 'curadoria' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['aplicom']
    if 'prompts' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['prompts']
    if 'metodologia do trabalho' in nome_norm:
        return TITULOS_OFICIAIS_ABNT['caderno_estudos']
        
    limpo = re.sub(r'^\++', '', nome)
    limpo = re.sub(r'\.(txt|pdf)$', '', limpo, flags=re.I).strip()
    return limpo

def assegurar_modelo_valido(llm):
    """Garante que qualquer instância de ChatGoogleGenerativeAI use gemini-3.5-flash-lite caso esteja com modelo descontinuado ou sem cota."""
    if hasattr(llm, "model") and llm.model:
        nome = str(llm.model)
        if "2.5" in nome or "1.5" in nome or "3.8" in nome or nome in ["gemini-2.5-flash", "models/gemini-2.5-flash", "gemini-1.5-flash", "models/gemini-1.5-flash", "gemini-3.8-flash"]:
            llm.model = "gemini-3.5-flash-lite"
    return llm

@st.cache_resource
def carregar_llm(api_key: str = None, temperature: float = LLM_TEMPERATURE, model_name: str = None):
    """Inicializa o modelo ChatGoogleGenerativeAI padrão para diálogos acadêmicos."""
    chave = (api_key or GOOGLE_API_KEY or "").strip()
    if not chave:
        st.error("Chave de API do Google (GOOGLE_API_KEY) não encontrada!")
        st.stop()
    modelo = model_name or LLM_MODEL or "gemini-3.5-flash-lite"
    if "2.5" in str(modelo) or "1.5" in str(modelo) or "3.8" in str(modelo):
        modelo = "gemini-3.5-flash-lite"
    return ChatGoogleGenerativeAI(
        model=modelo,
        google_api_key=chave,
        temperature=temperature
    )

@st.cache_resource
def carregar_llm_estrito(api_key: str = None, model_name: str = None):
    """Inicializa o modelo ChatGoogleGenerativeAI com temperatura zero para máxima fidelidade científica."""
    chave = (api_key or GOOGLE_API_KEY or "").strip()
    if not chave:
        st.error("Chave de API do Google (GOOGLE_API_KEY) não encontrada!")
        st.stop()
    modelo = model_name or LLM_MODEL or "gemini-3.5-flash-lite"
    if "2.5" in str(modelo) or "1.5" in str(modelo) or "3.8" in str(modelo):
        modelo = "gemini-3.5-flash-lite"
    return ChatGoogleGenerativeAI(
        model=modelo,
        google_api_key=chave,
        temperature=0.0
    )


def _eh_erro_transitorio_ou_modelo(err: Exception) -> bool:
    """Identifica falhas temporárias de sobrecarga/cota (503/429) ou modelo indisponível (404)."""
    msg = str(err).lower()
    marcadores = (
        "503", "unavailable", "high demand", "overloaded",
        "429", "resource_exhausted", "quota",
        "404", "not_found", "available", "2.5"
    )
    return any(m in msg for m in marcadores)


def _eh_erro_modelo_inexistente(err: Exception) -> bool:
    """Identifica erro de modelo não encontrado (404/NOT_FOUND), que não exige espera antes do fallback."""
    msg = str(err).lower()
    return "404" in msg or "not_found" in msg


def _montar_tentativas_modelo(llm) -> list[tuple[str, float]]:
    """Define a sequência de tentativas: 3x no modelo principal (com backoff) + modelos ativos alternativos."""
    modelo_atual = str(getattr(llm, "model", "") or LLM_MODEL or "gemini-3.5-flash-lite").replace("models/", "")
    tentativas = [
        (modelo_atual, 0.0),
        (modelo_atual, 2.0),
        (modelo_atual, 4.0),
    ]
    for alt in FALLBACK_MODELS:
        if alt != modelo_atual:
            tentativas.append((alt, 1.5))
    return tentativas


def _instanciar_llm_alternativo(llm_base, modelo: str):
    """Cria instância separada de ChatGoogleGenerativeAI sem mutar o recurso em cache do Streamlit."""
    chave = getattr(llm_base, "google_api_key", None)
    if hasattr(chave, "get_secret_value"):
        chave = chave.get_secret_value()
    chave = (str(chave) if chave else GOOGLE_API_KEY or "").strip()
    temperatura = getattr(llm_base, "temperature", LLM_TEMPERATURE)
    return ChatGoogleGenerativeAI(
        model=modelo,
        google_api_key=chave,
        temperature=temperatura,
    )


def _executar_invoke_com_resiliencia(llm, executor_fn):
    """Executa chamadas síncronas ao LLM com backoff exponencial e fallback entre modelos."""
    ultimo_erro = None
    erro_relevante = None
    for idx, (modelo, espera_base) in enumerate(_montar_tentativas_modelo(llm)):
        if idx > 0 and espera_base > 0 and not (ultimo_erro and _eh_erro_modelo_inexistente(ultimo_erro)):
            time.sleep(espera_base + random.uniform(0.2, 0.8))
        llm_atual = llm if idx == 0 else _instanciar_llm_alternativo(llm, modelo)
        try:
            return executor_fn(llm_atual)
        except Exception as e:
            ultimo_erro = e
            if erro_relevante is None or not _eh_erro_modelo_inexistente(e):
                erro_relevante = e
            if not _eh_erro_transitorio_ou_modelo(e):
                raise e
    raise erro_relevante or ultimo_erro


def _executar_stream_com_resiliencia(llm, stream_fn):
    """Executa streaming do LLM com backoff, fallback e separador limpo caso caia no meio da geração."""
    ultimo_erro = None
    erro_relevante = None
    ja_emitiu_texto = False
    for idx, (modelo, espera_base) in enumerate(_montar_tentativas_modelo(llm)):
        if idx > 0 and espera_base > 0 and not (ultimo_erro and _eh_erro_modelo_inexistente(ultimo_erro)):
            time.sleep(espera_base + random.uniform(0.2, 0.8))
        llm_atual = llm if idx == 0 else _instanciar_llm_alternativo(llm, modelo)
        precisa_separador = ja_emitiu_texto
        try:
            for chunk in stream_fn(llm_atual):
                txt = extrair_texto_conteudo(chunk)
                if txt:
                    if precisa_separador:
                        yield "\n\n---\n*(Instabilidade momentânea na conexão — retomando resposta completa abaixo:)*\n\n"
                        precisa_separador = False
                    ja_emitiu_texto = True
                    yield txt
            return
        except Exception as e:
            ultimo_erro = e
            if erro_relevante is None or not _eh_erro_modelo_inexistente(e):
                erro_relevante = e
            if not _eh_erro_transitorio_ou_modelo(e):
                raise e
    raise erro_relevante or ultimo_erro


def extrair_tema_documento_estrategico(documento_texto: str) -> str:
    """Extrai o tema delimitado ou subtópico de um Documento Estratégico em Markdown."""
    if not documento_texto:
        return ""
    
    padroes = [
        r'[\-\*]?\s*\*\*(?:Subárea\s*/\s*)?(?:Tópico\s*Delimitado|Tema\s*Delimitado|Delimitação\s*Temática)\s*:\*\*\s*(.+)',
        r'###\s*Caminho\s*A[^\:\n]*\:\s*(.+)',
        r'[\-\*]?\s*\*\*Grande\s*Área\s*:\*\*\s*(.+)'
    ]
    
    for padrao in padroes:
        match = re.search(padrao, documento_texto, re.IGNORECASE)
        if match:
            tema = match.group(1).strip()
            # Remove marcadores de exemplo [exemplo]
            tema = re.sub(r'\[(.*?)\]', r'\1', tema).strip()
            # Remove markdown e aspas
            tema = tema.replace("*", "").replace('"', '').replace("'", "").replace("`", "").strip()
            if tema and not tema.startswith("[") and not tema.startswith("<"):
                palavras = tema.split()
                return " ".join(palavras[:6]) if len(palavras) > 6 else tema

    return ""

def gerar_titulo_conversa(llm, historico_texto: str, modo: str = "estrategia") -> str:
    """Usa o LLM para identificar o assunto principal e criar um título curto (máx 5 palavras)."""
    if modo == "rag_estrito":
        template_titulo = (
            "Você é um orientador acadêmico. Com base na consulta metodológica ou auditoria a seguir, "
            "crie um título curto e descritivo (entre 2 e 5 palavras) que resuma o foco da dúvida ou documento. "
            "Exemplos de bons títulos: 'Auditoria de Anteprojeto', 'Validação de Hipótese Científica', "
            "'Critérios de Amostragem', 'Estruturação da Metodologia'.\n"
            "Regras: Não use emojis, não use aspas, não escreva 'Título:', responda APENAS com o título curto.\n\n"
            "CONTEÚDO:\n{historico}\n\nTÍTULO CURTO:"
        )
    else:
        template_titulo = (
            "Você é um orientador acadêmico. Com base no diálogo a seguir, identifique o TEMA DE PESQUISA "
            "ou área de investigação delimitada pelo aluno e crie um título curto e formal (entre 2 a 5 palavras). "
            "Exemplos de bons títulos: 'Visão Computacional no Glaucoma', 'LLMs em Prontuários Médicos', "
            "'Otimização de Redes com GNNs'.\n"
            "Regras: Não use emojis, não use aspas, não escreva 'Título:', responda APENAS com o nome do tema de pesquisa.\n\n"
            "HISTÓRICO:\n{historico}\n\nTEMA DE PESQUISA:"
        )
    prompt = PromptTemplate.from_template(template_titulo)
    try:
        resultado = _executar_invoke_com_resiliencia(
            llm,
            lambda m: (prompt | m).invoke({"historico": historico_texto}),
        )
        texto = extrair_texto_conteudo(resultado)
        texto = texto.strip().replace('"', '').replace("'", "").replace("`", "")
        # Remove prefixos indesejados caso o modelo responda 'Título: ...' ou 'Tema: ...'
        texto = re.sub(r'^(T[íi]tulo|Tema|Tema de Pesquisa|Assunto)\s*:\s*', '', texto, flags=re.IGNORECASE).strip()
        linhas = [l.strip() for l in texto.split('\n') if l.strip()]
        titulo = linhas[0] if linhas else texto
        palavras = titulo.split()
        return " ".join(palavras[:6]) if len(palavras) > 6 else titulo
    except Exception as e:
        print(f"Erro ao gerar título: {e}")
        return ""

def gerar_proxima_pergunta_dinamica(llm, historico_texto: str) -> str:
    """Gera a próxima pergunta afuniladora e 4 opções para a fase de coleta (síncrono)."""
    llm = assegurar_modelo_valido(llm)
    template = """Você é um orientador de pesquisa experiente e a sua missão é conduzir uma entrevista socrática para ajudar um aluno a definir seu projeto de pesquisa acadêmica, guiando-o desde uma área ampla até um tópico específico, rigoroso e exequível.

**Regras:**
1. **Analise o histórico completo da conversa** para entender o contexto atual e a última resposta do aluno.
2. **Formule a próxima pergunta** de forma clara, reflexiva e direta em português do Brasil, estimulando o afunilamento da ideia.
3. **Ofereça exatamente 4 opções** concretas, fundamentadas e acessíveis de aprofundamento.
4. **Formate as opções** como uma lista numerada, de 1 a 4, com cada opção numa nova linha.
5. **Tom didático e acessível:** Mantenha um tom encorajador, claro e objetivo. Evite jargões herméticos ou linguagem excessivamente rebuscada, preservando a seriedade e o rigor acadêmico sem emojis ou gírias.
6. **Responda apenas com a pergunta e as opções**, sem qualquer texto adicional antes ou depois.

**HISTÓRICO DA CONVERSA:**
{historico}

**PRÓXIMA PERGUNTA:**"""
    prompt = PromptTemplate.from_template(template)
    resultado = _executar_invoke_com_resiliencia(
        llm,
        lambda m: (prompt | m).invoke({"historico": historico_texto}),
    )
    return extrair_texto_conteudo(resultado)

def stream_gerar_proxima_pergunta(llm, historico_texto: str, vectordb=None):
    """Gera a próxima pergunta afuniladora e 4 opções em streaming com alta responsividade."""
    llm = assegurar_modelo_valido(llm)
    template = """Você é um orientador de pesquisa experiente e a sua missão é conduzir uma entrevista socrática para ajudar um aluno a delimitar seu projeto de pesquisa acadêmica, guiando-o desde uma área ampla até um tópico específico, rigoroso e exequível.

**Regras:**
1. **Analise o histórico completo da conversa** para entender o contexto atual e a última contribuição do aluno.
2. **Formule a próxima pergunta** de forma clara, reflexiva e direta em português do Brasil, estimulando o afunilamento temático.
3. **Ofereça exatamente 4 opções** metodologicamente consistentes, inovadoras e acessíveis de aprofundamento.
4. **Formate as opções** rigorosamente como lista numerada de 1 a 4, cada qual em uma linha separada.
5. **Tom didático e acessível:** Mantenha um tom encorajador, claro e objetivo. Evite jargões herméticos ou linguagem excessivamente rebuscada, preservando a seriedade e o rigor acadêmico sem emojis ou gírias.
6. **Responda estritamente com a pergunta seguida das 4 opções**, sem saudações redundantes ou introduções.

**HISTÓRICO DA CONVERSA:**
{historico}

**PRÓXIMA PERGUNTA:**"""
    prompt = PromptTemplate.from_template(template)
    yield from _executar_stream_com_resiliencia(
        llm,
        lambda m: (prompt | m).stream({"historico": historico_texto}),
    )

TEMPLATE_DOCUMENTO_ESTRATEGICO = """Você é um orientador e estrategista acadêmico sênior. 
Com base em todo o HISTÓRICO da entrevista com o aluno, elabore um Documento Estratégico de Pesquisa detalhado, aprofundado e completo em Markdown (em português do Brasil).

Não seja superficial. Desenvolva cada seção com clareza conceitual, exemplos práticos, linguagem didática e rigor metodológico.

HISTÓRICO DA ENTREVISTA:
{historico}

DOCUMENTO ESTRATÉGICO DE PESQUISA (ESTRUTURA OBRIGATÓRIA):

# Estratégia de Pesquisa Acadêmica

## 1. Diagnóstico do Perfil e Delimitação Temática
- **Grande Área:** [Área identificada]
- **Subárea / Tópico Delimitado:** [Delimitação resultante do afunilamento]
- **Problema de Pesquisa:** [Descrição aprofundada do problema e da dor prática/teórica que o trabalho busca resolver]
- **Pergunta Norteadora:** [A pergunta de pesquisa central em formato formal de interrogação]

## 2. Caminhos Metodológicos Propostos

### Caminho A (Abordagem Principal): [Nome Detalhado da Abordagem Principal]
- **Descrição da Proposta:** [Como funciona esta abordagem, arquitetura ou técnica pretendida]
- **Objetivo Geral & Específicos:** [O que se pretende demonstrar, validar ou alcançar cientificamente — sem transformar em lista sequencial de tarefas operacionais]
- **Hipótese Norteadora e Baseline Comparativo:** [Formule a hipótese testável, indique o baseline ou referência do estado da arte para comparação e defina o critério objetivo para confirmar ou refutar a hipótese]
- **Delineamento Metodológico e Dados:** [Descreva especificamente como a hipótese será testada: protocolo experimental ou analítico, tratamento dos dados, bases abertas ou alternativas viáveis, métricas de comparação e critérios de validade. NÃO inclua revisão bibliográfica nem etapas de cronograma neste campo]
- **Por que este caminho é promissor:** [Contribuição científica e relevância]
- **Riscos e Mitigações:** [Principais desafios técnicos/metodológicos e estratégias concretas de contingência]

### Caminho B (Abordagem Alternativa): [Nome Detalhado da Abordagem Alternativa]
- **Descrição da Proposta:** [Abordagem alternativa para o mesmo tema com foco ou escopo diferente]
- **Objetivo Geral & Específicos:** [O que se pretende demonstrar, validar ou alcançar cientificamente — sem transformar em lista sequencial de tarefas operacionais]
- **Hipótese Norteadora e Baseline Comparativo:** [Formule a hipótese testável, indique o baseline ou referência do estado da arte para comparação e defina o critério objetivo para confirmar ou refutar a hipótese]
- **Delineamento Metodológico e Dados:** [Descreva especificamente como a hipótese será testada: protocolo experimental ou analítico, tratamento dos dados, bases abertas ou alternativas viáveis, métricas de comparação e critérios de validade. NÃO inclua revisão bibliográfica nem etapas de cronograma neste campo]
- **Por que este caminho é promissor:** [Diferencial em relação ao Caminho A]
- **Riscos e Mitigações:** [Principais desafios técnicos/metodológicos e estratégias concretas de contingência]

## 3. Encaminhamentos Iniciais e Alinhamento com a Orientação
1. **Mapeamento Inicial da Literatura:** [Palavras-chave, bases científicas e autores centrais para o levantamento bibliográfico no cronograma]
2. **Preparação do Ambiente e Acesso aos Dados:** [Coleta, ferramentas e configuração inicial do pipeline]
3. **Alinhamento com Orientador:** [Pontos centrais da hipótese, método e dados a validar com o orientador humano]

## 4. Cronograma Estimado de Execução por Etapas
- **Etapa 1 (Fundamentação Teórica e Estado da Arte):** [Mapeamento da literatura, leitura crítica e fichamento de trabalhos correlatos]
- **Etapa 2 (Coleta de Dados e Ambiente Experimental):** [Obtenção e validação dos dados/datasets, configuração de ferramentas e pipeline]
- **Etapa 3 (Execução Metodológica e Avaliação):** [Desenvolvimento/aplicação do método, condução dos testes e extração das métricas]
- **Etapa 4 (Análise dos Resultados e Redação Final):** [Interpretação crítica dos achados, discussão e escrita do relatório de pesquisa]
"""

def gerar_documento_estrategico(llm, historico_texto: str) -> str:
    """Gera o documento de estratégia de pesquisa em Markdown a partir do histórico (síncrono)."""
    llm = assegurar_modelo_valido(llm)
    prompt = PromptTemplate.from_template(TEMPLATE_DOCUMENTO_ESTRATEGICO)
    resultado = _executar_invoke_com_resiliencia(
        llm,
        lambda m: (prompt | m).invoke({"historico": historico_texto}),
    )
    return extrair_texto_conteudo(resultado)

def stream_gerar_documento_estrategico(llm, historico_texto: str):
    """Gera o documento de estratégia de pesquisa em formato de streaming."""
    llm = assegurar_modelo_valido(llm)
    prompt = PromptTemplate.from_template(TEMPLATE_DOCUMENTO_ESTRATEGICO)
    yield from _executar_stream_com_resiliencia(
        llm,
        lambda m: (prompt | m).stream({"historico": historico_texto}),
    )

class DialogoAcademicoAgent:
    """Agente conversacional com memória contextual e consulta integrada aos manuais RAG."""
    def __init__(self, llm, vectordb, historico_mensagens: list):
        self.llm = assegurar_modelo_valido(llm)
        self.vectordb = vectordb
        self.historico_mensagens = historico_mensagens

    def invoke(self, inputs: dict, config: dict = None) -> dict:
        pergunta = inputs.get("input", "")
        
        # Consulta semântica aos manuais de pesquisa
        try:
            docs = self.vectordb.similarity_search(pergunta, k=3)
            contexto = "\n\n".join([
                f"[Manual: {formatar_nome_fonte(doc.metadata.get('source', 'Referência'))}]\n{doc.page_content}"
                for doc in docs
            ]) if docs else ""
        except Exception as e:
            print(f"Aviso na busca vetorial do diálogo: {e}")
            contexto = ""
            
        msgs_recentes = self.historico_mensagens[-8:] if len(self.historico_mensagens) > 8 else self.historico_mensagens
        historico_str = "\n".join([f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs_recentes])
        
        prompt = (
            "Você é um orientador e estrategista acadêmico experiente na área de Computação e Metodologia Científica.\n"
            "Sua missão é continuar a conversa com o aluno, tirando dúvidas sobre o projeto de pesquisa, aprofundando o tema e orientando os próximos passos.\n\n"
            f"HISTÓRICO RECENTE DA CONVERSA:\n{historico_str}\n\n"
            f"TRECHOS DE MANUAIS METODOLÓGICOS RELEVANTES:\n{contexto}\n\n"
            f"PERGUNTA DO ALUNO: {pergunta}\n\n"
            "Responda de forma didática, encorajadora, estruturada e em português do Brasil, fundamentando suas recomendações com rigor acadêmico."
        )
        
        try:
            resposta_raw = _executar_invoke_com_resiliencia(self.llm, lambda m: m.invoke(prompt))
            resposta = extrair_texto_conteudo(resposta_raw)
        except Exception as e:
            resposta = f"Ocorreu um erro ao processar a resposta: {e}"
            
        return {"output": resposta}

    def stream(self, inputs: dict):
        """Gera resposta em formato streaming."""
        pergunta = inputs.get("input", "")
        
        # Consulta semântica aos manuais de pesquisa
        try:
            docs = self.vectordb.similarity_search(pergunta, k=3)
            contexto = "\n\n".join([
                f"[Manual: {formatar_nome_fonte(doc.metadata.get('source', 'Referência'))}]\n{doc.page_content}"
                for doc in docs
            ]) if docs else ""
        except Exception as e:
            print(f"Aviso na busca vetorial do diálogo: {e}")
            contexto = ""
            
        msgs_recentes = self.historico_mensagens[-8:] if len(self.historico_mensagens) > 8 else self.historico_mensagens
        historico_str = "\n".join([f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs_recentes])
        
        prompt = (
            "Você é um orientador e estrategista acadêmico experiente na área de Computação e Metodologia Científica.\n"
            "Sua missão é continuar a conversa com o aluno, tirando dúvidas sobre o projeto de pesquisa, aprofundando o tema e orientando os próximos passos.\n\n"
            f"HISTÓRICO RECENTE DA CONVERSA:\n{historico_str}\n\n"
            f"TRECHOS DE MANUAIS METODOLÓGICOS RELEVANTES:\n{contexto}\n\n"
            f"PERGUNTA DO ALUNO: {pergunta}\n\n"
            "Responda de forma didática, encorajadora, estruturada e em português do Brasil, fundamentando suas recomendações com rigor acadêmico."
        )
        
        yield from _executar_stream_com_resiliencia(self.llm, lambda m: m.stream(prompt))

def stream_dialogo_academico(llm, vectordb, pergunta: str, historico_mensagens: list):
    """Executa a busca RAG no ChromaDB e gera resposta em streaming para o diálogo livre com o orientador."""
    llm = assegurar_modelo_valido(llm)
    try:
        docs = vectordb.similarity_search(pergunta, k=3)
        contexto = "\n\n".join([
            f"[Manual: {formatar_nome_fonte(doc.metadata.get('source', 'Referência'))}]\n{doc.page_content}"
            for doc in docs
        ]) if docs else ""
    except Exception as e:
        print(f"Aviso na busca vetorial do diálogo: {e}")
        contexto = ""
        
    msgs_recentes = historico_mensagens[-8:] if len(historico_mensagens) > 8 else historico_mensagens
    historico_str = "\n".join([f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs_recentes])
    
    prompt = (
        "Você é um orientador e estrategista acadêmico experiente na área de Computação e Metodologia Científica.\n"
        "Sua missão é continuar a conversa com o aluno, tirando dúvidas sobre o projeto de pesquisa, aprofundando o tema e orientando os próximos passos.\n\n"
        f"HISTÓRICO RECENTE DA CONVERSA:\n{historico_str}\n\n"
        f"TRECHOS DE MANUAIS METODOLÓGICOS RELEVANTES:\n{contexto}\n\n"
        f"PERGUNTA DO ALUNO: {pergunta}\n\n"
        "Responda de forma didática, encorajadora, estruturada e em português do Brasil, fundamentando suas recomendações com rigor acadêmico."
    )
    
    yield from _executar_stream_com_resiliencia(
        llm,
        lambda m: m.stream(prompt),
    )

def inicializar_agente_de_dialogo(llm, vectordb, historico_mensagens: list):
    """Inicializa o agente para diálogo livre pós-estratégia com RAG."""
    return DialogoAcademicoAgent(llm, vectordb, historico_mensagens)

def stream_resposta_rag_estrito(llm, vectordb, pergunta: str, historico_mensagens: list, documento_aluno: str = None):
    """Executa a busca RAG no ChromaDB e gera resposta em streaming com rigor científico e citação de fontes."""
    llm = assegurar_modelo_valido(llm)
    # Se houver documento anexado pelo pesquisador, amplia a busca e o recorte conceitual
    tem_documento = bool(documento_aluno and documento_aluno.strip())
    termo_busca = pergunta
    if tem_documento:
        termo_busca = (
            f"{pergunta} metodologia cientifica problema de pesquisa hipotese objetivos "
            "delineamento experimental validacao metricas amostragem cronograma"
        )

    docs = vectordb.similarity_search(termo_busca, k=8 if tem_documento else 5)

    if docs:
        contexto = "\n\n".join([
            f"--- TRECHO DA LITERATURA ({formatar_nome_fonte(doc.metadata.get('source', 'Manual'))}) ---\n{doc.page_content}"
            for doc in docs
        ])
    else:
        contexto = "Nenhum trecho relevante foi recuperado da base de dados."

    # Prepara histórico resumido recente
    msgs_recentes = historico_mensagens[-6:] if len(historico_mensagens) > 6 else historico_mensagens
    historico_str = "\n".join([f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs_recentes])

    bloco_doc = ""
    if documento_aluno and documento_aluno.strip():
        doc_limpo = documento_aluno.strip()
        aviso_corte = ""
        if len(doc_limpo) > MAX_CHARS_DOCUMENTO_ALUNO:
            aviso_corte = (
                f"\n[Observação: documento extenso com {len(doc_limpo)} caracteres; "
                f"foram considerados os primeiros {MAX_CHARS_DOCUMENTO_ALUNO} caracteres.]\n"
            )
        bloco_doc = (
            "\nDOCUMENTO / TEXTO SUBMETIDO PELO PESQUISADOR:\n"
            "```\n"
            f"{doc_limpo[:MAX_CHARS_DOCUMENTO_ALUNO]}\n"
            "```\n"
            f"{aviso_corte}"
            "DIRETRIZ DE ANÁLISE APROFUNDADA (PARECER ESTRUTURADO):\n"
            "Não seja breve nem superficial. Produza uma auditoria metodológica detalhada e fundamentada nos trechos recuperados, "
            "organizando o parecer obrigatoriamente nas cinco seções abaixo:\n"
            "1. **Diagnóstico Geral e Alinhamento Temático:** síntese do escopo identificado, maturidade atual e adequação acadêmica.\n"
            "2. **Congruências e Pontos Fortes:** o que já está bem estruturado no texto, conectando explicitamente aos conceitos dos trechos da literatura.\n"
            "3. **Análise Crítica por Dimensão Metodológica:** avalie separadamente (a) delimitação do problema e pergunta norteadora, "
            "(b) formulação de hipótese/objetivos testáveis, (c) separação clara entre método científico vs. cronograma/tarefas operacionais, "
            "(d) procedimentos de coleta, dados, baseline e métricas de validação, e (e) riscos e limitações.\n"
            "4. **Recomendações Práticas e Exemplos de Reformulação:** para cada lacuna relevante, indique exatamente o que ajustar e forneça sugestões concretas de reescrita aplicadas ao tema do documento.\n"
            "5. **Prioridades Imediatas:** lista enxuta do que o pesquisador deve corrigir primeiro antes de avançar.\n"
        )

    template_estrito = """Você é um Consultor e Metodólogo Científico sênior, com rigor conceitual e fidelidade à literatura acadêmica.

Sua missão é responder à consulta metodológica do pesquisador com base ESTRITAMENTE nos fragmentos de manuais e livros fornecidos abaixo.
{bloco_documento}
DIRETRIZES DE FIDELIDADE (ANTI-ALUCINAÇÃO):
1. Use SOMENTE os conceitos, normas e métodos presentes nos TRECHOS DA LITERATURA CIENTÍFICA fornecidos. Não invente regras que não constem no texto.
2. Se a informação não constar nos trechos fornecidos, declare: "Com base na literatura acadêmica disponível no sistema, não foi possível encontrar informações suficientes para responder a este ponto específico com exatidão." e recomende qual tipo de literatura buscar.
3. Mantenha tom formal, didático, objetivo e estruturado em Língua Portuguesa (Brasil).
4. REGRA DE FINALIZAÇÃO: NÃO escreva seção de 'Obras e Manuais Consultados' nem lista de referências ao final da resposta; encerre após as recomendações, pois o sistema adiciona a listagem oficial de fontes automaticamente.

TRECHOS DA LITERATURA CIENTÍFICA:
{contexto}

HISTÓRICO DA CONVERSA:
{historico}

CONSULTA DO PESQUISADOR:
{pergunta}

PARECER METODOLÓGICO FUNDAMENTADO:"""

    prompt = PromptTemplate.from_template(template_estrito)
    yield from _executar_stream_com_resiliencia(
        llm,
        lambda m: (prompt | m).stream({
            "contexto": contexto,
            "historico": historico_str,
            "pergunta": pergunta,
            "bloco_documento": bloco_doc,
        }),
    )
            
    # Adiciona a citação formatada das fontes encontradas (única listagem oficial)
    fontes_unicas = sorted(list(set(
        formatar_nome_fonte(doc.metadata.get('source', 'Manual'))
        for doc in docs if doc.metadata.get('source')
    )))
    if fontes_unicas:
        fontes_md = "\n\n---\n**Obras e Manuais Consultados na Base:**\n" + "\n".join([f"- *{f}*" for f in fontes_unicas])
        yield fontes_md

