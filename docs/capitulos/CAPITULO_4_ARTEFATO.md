# 4 O ARTEFATO: ARQUITETURA E IMPLEMENTAÇÃO DO AGENTE

Este capítulo descreve a engenharia do agente conversacional unificado desenvolvido neste trabalho — organizado em três etapas sequenciais: **Entrevista Socrática (`COLETA`)**, **Síntese do Documento Estratégico (`GERACAO`)** e **Diálogo Metodológico Pós-Estratégia (`DIALOGO_ABERTO`)** — detalhando requisitos, arquitetura em camadas, base vetorial RAG, compilação em PDF, persistência em nuvem e resiliência operacional.

*(Nota: durante o desenvolvimento explorou-se um modo auxiliar separado de auditoria de arquivos externos, porém nenhum dos `14` participantes válidos o utilizou na coleta; por isso, esse recurso foi ocultado da interface principal em `app.py` e direcionado como trabalho futuro na Seção 6.4.)*

## 4.1 Requisitos do Artefato

A concepção do sistema orientou-se por **seis requisitos funcionais (RFs)** e **quatro requisitos não funcionais (RNFs)**:

* **RF1 — Identificação sem senha e histórico:** permitir acesso rápido via e-mail institucional ou matrícula e listar sessões anteriores salvas em nuvem;
* **RF2 — Entrevista socrática guiada (`COLETA`):** conduzir perguntas graduais oferecendo quatro alternativas clicáveis mais campo opcional de resposta livre;
* **RF3 — Síntese estruturada (`GERACAO`):** consolidar o histórico dialógico em Documento Estratégico contendo diagnóstico, pergunta norteadora, dois caminhos comparativos (com hipótese e *baseline*), riscos e cronograma em etapas;
* **RF4 — Exportação tipográfica em PDF:** compilar o documento em relatório formatado com margem de segurança e correção de quebras indevidas;
* **RF5 — Diálogo metodológico pós-estratégia (`DIALOGO_ABERTO`):** oferecer *chat* contextualizado após o PDF, apoiado por recuperação vetorial (RAG) em `21` obras de metodologia científica;
* **RF6 — Persistência e rastreabilidade:** registrar sessões, turnos, escolhas, documentos gerados e *feedbacks* opcionais no Google Cloud Firestore.

Quanto aos atributos de qualidade: **RNF1 (fluidez)** visa respostas rápidas na coleta socrática (sem sobrecarga vetorial); **RNF2 (usabilidade)** reduz o esforço de digitação por meio de botões com texto completo sem truncamento; **RNF3 (resiliência)** mitiga instabilidades de APIs externas (`HTTP 429/503`) com retentativas e modelo alternativo; e **RNF4 (segurança e credenciais)** mantém segredos isolados em `.env`/`st.secrets`, trafega via HTTPS e não armazena senhas de usuários.

## 4.2 Arquitetura Geral em Camadas

O sistema adota arquitetura em três camadas desacopladas em Python, ilustrada na Figura 4.1 e sintetizada no Quadro 4.1.

**Figura 4.1 – Arquitetura em Camadas do Agente Conversacional Unificado**

![Arquitetura em Camadas do Agente Conversacional Unificado](../figuras/fig4_1_arquitetura_camadas.png)

Fonte: Elaborado pelo autor (2026).

**Quadro 4.1 – Especificação dos Módulos e Tecnologias da Arquitetura**

| Camada | Módulo / Arquivo | Responsabilidade Principal | Tecnologias |
| :--- | :--- | :--- | :--- |
| **Apresentação** | `app.py` | Interface web unificada nas fases `COLETA`, `GERACAO` e `DIALOGO_ABERTO`, botões dinâmicos e histórico lateral. | Python, Streamlit |
| **Cognição e RAG** | `services/ai_service.py` | Orquestrador socrático (`T = 0,8`, sem RAG), geração do Documento Estratégico, diálogo pós-estratégia (`RAG`, `k = 3`), *retry* e *fallback*. | LangChain, `gemini-3.5-flash-lite` (principal), `gemini-3.8-flash` (*fallback*) |
| **Base Vetorial** | `services/rag_service.py` e `pipeline/` | Ingestão dos `21` manuais, fragmentação semântica, geração de *embeddings* e busca local por similaridade de cosseno. | PyMuPDF (ingestão), `RecursiveCharacterTextSplitter`, `models/gemini-embedding-001`, ChromaDB |
| **Diagramação PDF** | `services/pdf_service.py` | Sanitização Latin-1/LaTeX, prevenção de quebras de palavras e compilação tipográfica com *cache* (`@st.cache_data`). | FPDF2, RegEx |
| **Persistência** | `services/firebase_service.py` | Persistência atômica de sessões (`conversas`), turnos (`mensagens`), documentos gerados e avaliações rápidas (`feedbacks`). | Google Cloud Firestore |

Fonte: Elaborado pelo autor (2026).

## 4.3 Etapa 1: Entrevista Socrática Desacoplada (`COLETA`)

### 4.3.1 Por que Desacoplar a Coleta do RAG

Nos testes do Ciclo 1 da DSR (Quadro 3.1), acionar buscas vetoriais em cada turno inicial de ideação elevava o tempo até o primeiro *token* (TTFT) para `3,5 s a 4,8 s` e introduzia trechos de manuais antes mesmo de o estudante definir sua área de interesse (SHI et al., 2023). Ao desacoplar a fase `COLETA` do ChromaDB, o fluxo socrático opera com TTFT exploratório em torno de `1,2 s` em ambiente de desenvolvimento e mantém a conversa focada no afunilamento do tema.

### 4.3.2 Engenharia de *Prompts*, Botões e Critério de Parada

A entrevista (`stream_gerar_proxima_pergunta`) opera com `gemini-3.5-flash-lite` sob temperatura `T = 0,8` para favorecer diversidade temática e didática. A cada rodada, o *prompt* instrui o agente a formular **uma única pergunta socrática progressiva** seguida por quatro alternativas estruturadas (`1–4`), convertidas pela interface em botões clicáveis (Figura 4.2), mantendo aberto o campo dissertativo para quem preferir redigir livremente.

O encerramento da entrevista ocorre de forma **manual**, por meio de botão explícito para gerar o Documento Estratégico assim que o estudante julgar que seu tema está suficientemente delimitado — decisão que preserva a autonomia do usuário, embora tenha permitido sessões muito longas quando faltou indicador visual de progresso (Seção 5.5).

**Figura 4.2 – Interface da Entrevista Socrática Guiada (Fase `COLETA`)**

![Interface da Entrevista Socrática Guiada na Fase COLETA](../../Pictures/tcc/agente%201.png)

Fonte: Elaborado pelo autor — captura real da aplicação (2026).

## 4.4 Etapa 2: Documento Estratégico e Motor PDF (`GERACAO`)

Ao acionar a consolidação, o histórico completo é enviado à rotina `stream_gerar_documento_estrategico` — que compartilha a mesma temperatura `T = 0,8` (`LLM_TEMPERATURE`) definida em `config.py` com as demais etapas — produzindo um plano em Markdown dividido em quatro seções padronizadas:

1. **Diagnóstico do Perfil e Delimitação Temática:** grande área, subárea, problema e **Pergunta Norteadora** em formato interrogativo;
2. **Caminhos Metodológicos Propostos:** comparação entre **Caminho A (Principal)** e **Caminho B (Alternativo)**, ambos trazendo descrição, objetivos, **Hipótese Norteadora e *Baseline* Comparativo**, **Delineamento Metodológico e Dados** (sem revisão bibliográfica nem cronograma) e **Riscos e Mitigações**;
3. **Encaminhamentos Iniciais e Alinhamento com a Orientação:** termos-chave para busca bibliográfica, preparação de dados/ambiente (priorizando bases abertas) e pontos para validar com o orientador humano;
4. **Cronograma Estimado de Execução por Etapas:** quatro fases neutras desacopladas do método científico (Fundamentação Teórica; Coleta de Dados e Ambiente; Execução e Avaliação; Análise e Redação Final).

Na sequência, `services/pdf_service.py` (FPDF2) converte o Markdown em PDF aplicando normalização Latin-1/LaTeX, margem de segurança de `3,5 mm` e rotina heurística `corrigir_palavras_quebradas` com *cache* (`@st.cache_data`). A Figura 4.3 apresenta um exemplo real gerado no Ciclo 3 (`P11`, Ciência da Computação — Modelagem Dimensional de Kimball no SIGAA/UFPE), exibindo cabeçalho padronizado, delimitação temática e a seção obrigatória **Hipótese Norteadora e *Baseline* Comparativo** do Caminho A.

**Figura 4.3 – Recorte Tipográfico de um Documento Estratégico do Ciclo 3 em PDF (FPDF2, Páginas 1 e 2 de `P11`)**

![Recorte Tipográfico de um Documento Estratégico do Ciclo 3 em PDF — Página 1](../figuras/fig4_3_pdf_ciclo3_p1.png)

![Recorte Tipográfico de um Documento Estratégico do Ciclo 3 em PDF — Página 2](../figuras/fig4_3_pdf_ciclo3_p2.png)

Fonte: Elaborado pelo autor — renderização real via `services/pdf_service.py` de `P11` (2026).

## 4.5 Etapa 3: Diálogo Metodológico Pós-Estratégia com RAG (`DIALOGO_ABERTO`)

Após a geração do PDF, a conversa permanece aberta na fase `DIALOGO_ABERTO` (`stream_dialogo_academico`), momento em que o estudante pode esclarecer dúvidas sobre cronograma, riscos, validação ou comparação entre os Caminhos A e B.

### 4.5.1 Base Curada e *Pipeline* de Vetorização

O acervo indexado reúne **`21` obras de referência** — predominando manuais gerais de metodologia científica, produção acadêmica e pesquisa bibliográfica, ao lado de referências específicas de Computação —, incluindo Wazlawick (2014), Berndtsson et al. (2008), Gil (2017), Lakatos e Marconi (2017), Prodanov e Freitas (2013), Traina e Traina Jr. (2009), Koller, Couto e Hohendorff (2014), além de guias recentes do acervo indexado sobre uso responsável de IA na pesquisa (*Agentes Inteligentes e Curadoria da Pesquisa Acadêmica*, UERJ/Aplicom, e *Guia Prático: Prompts para Pesquisa Acadêmica com Inteligência Artificial*). A relação completa das `21` obras integrantes do acervo encontra-se registrada em `services/ai_service.py` no repositório público. No `pipeline/`, os textos foram extraídos via **PyMuPDF**, fragmentados pelo algoritmo `RecursiveCharacterTextSplitter` em *chunks* de **`1.000` caracteres** com sobreposição (*chunk overlap*) de **`200` caracteres**, convertidos em vetores densos de **`3.072` dimensões** com `models/gemini-embedding-001` e gravados localmente no **ChromaDB**, totalizando **`5.839` fragmentos indexados**.

### 4.5.2 Recuperação Contextual (`k = 3`)

Em cada dúvida enviada no *chat* da fase `DIALOGO_ABERTO` (`stream_dialogo_academico`, que também compartilha `T = 0,8`), o sistema executa busca por similaridade de cosseno no ChromaDB recuperando os **`k = 3`** fragmentos mais relevantes e os injeta no *prompt* junto ao Documento Estratégico da sessão. Diferentemente da entrevista inicial, aqui o modelo fundamenta recomendações diretamente na literatura recuperada sem perder a contextualização ao projeto específico do aluno.

## 4.6 Persistência, Rastreabilidade e Resiliência Operacional

No Google Cloud Firestore, o módulo `services/firebase_service.py` organiza os registros na coleção `conversas` (com subcoleção `mensagens`), registrando identificador de sessão, fase (`COLETA`, `GERACAO`, `DIALOGO_ABERTO`), papel (`user`/`assistant`), opção selecionada e conteúdo integral do Documento Estratégico gerado, além da coleção opcional `feedbacks` (`bom`/`ruim` e comentário). Na análise empírica, os identificadores pessoais foram substituídos pelos códigos pseudonimizados `P01–P16`.

Para estabilidade em nuvem (`config.py` e `services/ai_service.py`), o sistema remapeia automaticamente nomes de modelos descontinuados para `gemini-3.5-flash-lite` (modelo principal), trata falhas `HTTP 429` e `HTTP 503` com **três tentativas de espera progressiva (*retry*)**, alterna automaticamente para **`gemini-3.8-flash` (*fallback*)** sob sobrecarga persistente e executa gravação atômica no banco somente após confirmação da resposta.

## Referências Bibliográficas Citadas neste Capítulo

BERNDTSSON, Mikael et al. **Thesis Projects**: A Guide for Students in Computer Science and Information Systems. 2. ed. London: Springer, 2008.

GIL, Antonio Carlos. **Como Elaborar Projetos de Pesquisa**. 6. ed. São Paulo: Atlas, 2017.

KOLLER, Silvia H.; COUTO, Maria Clara P. de; HOHENDORFF, Jean von (org.). **Manual de Produção Científica**. Porto Alegre: Artmed, 2014.

LAKATOS, Eva Maria; MARCONI, Marina de Andrade. **Fundamentos de Metodologia Científica**. 8. ed. São Paulo: Atlas, 2017.

PRODANOV, Cleber Cristiano; FREITAS, Ernani Cesar de. **Metodologia do Trabalho Científico**: Métodos e Técnicas da Pesquisa e do Trabalho Acadêmico. 2. ed. Novo Hamburgo: Feevale, 2013.

SHI, Freda et al. Large Language Models Can Be Easily Distracted by Irrelevant Context. In: **Proceedings of the 40th International Conference on Machine Learning (ICML 2023)**. PMLR, v. 202, p. 31210-31227, 2023.

TRAINA, Agma J. M.; TRAINA JR., Caetano. Como Fazer Pesquisa Bibliográfica. **Revista SBC Horizontes**, Porto Alegre: Sociedade Brasileira de Computação, v. 2, n. 2, p. 30-35, ago. 2009.

WAZLAWICK, Raul Sidnei. **Metodologia de Pesquisa para Ciência da Computação**. 2. ed. Rio de Janeiro: Elsevier / Campus, 2014.
