# 3 METODOLOGIA DA PESQUISA

Este capítulo descreve o enquadramento metodológico sob a *Design Science Research* (DSR), os três ciclos iterativos do artefato, o estudo exploratório de avaliação, a derivação bibliográfica do *checklist* estrutural `E1–E5`, os procedimentos descritivos e qualitativos de análise e as ameaças à validade.

## 3.1 Enquadramento Metodológico e *Design Science Research* (DSR)

Trata-se de uma pesquisa aplicada, de caráter tecnológico e abordagem mista (descritiva e qualitativa), combinando construção de artefato computacional e avaliação empírica exploratória (WAZLAWICK, 2014; GIL, 2017; PRODANOV; FREITAS, 2013). Adotou-se o paradigma da ***Design Science Research* (DSR)** (HEVNER et al., 2004), operacionalizado segundo o modelo iterativo de Vaishnavi e Kuechler (2015) em três ciclos de projeto e refinamento, resumidos no Quadro 3.1.

**Quadro 3.1 – Ciclos Iterativos de *Design Science Research* Aplicados ao Artefato**

| Ciclo DSR | Foco Principal | Evidências e Retornos Obtidos | Refinamentos Implementados |
| :--- | :--- | :--- | :--- |
| **Ciclo 1: Concepção e Prototipação** | Arquitetura inicial em fluxo unificado (Socrático + RAG + PDF + Firestore). | Testes internos indicaram aumento de latência (`3,5–4,8 s`/turno) e ruído conceitual ao acionar RAG nos turnos iniciais de ideação. | Desacoplamento da coleta socrática (sem RAG, `~1,2 s` até o primeiro *token* (TTFT)); uso do RAG (`k = 3`) restrito ao diálogo pós-estratégia; indexação de `21` obras (`5.839` fragmentos). |
| **Ciclo 2: Piloto Web (Out/2026)** | Validação inicial com `4` discentes (`P01–P04`) e qualidade tipográfica do PDF. | Quebras de palavras no PDF; pedidos de cronograma (`P01`), linguagem menos rebuscada (`P02`) e suporte a restrição de acesso a dados/artigos (`P03`). | Reconciliação textual (`corrigir_palavras_quebradas`) e margem de `3,5 mm` no PDF; consolidação dos retornos de `P01–P03` para refatoração. |
| **Ciclo 3: Refatoração Estrutural e Resiliência (Nov/2026)** | Completude estrutural do plano gerado, ajustes do Piloto e estabilidade para coleta ampliada. | Revisão crítica dos `4` PDFs do Piloto à luz de Wazlawick (2014) apontou ausência de hipótese pareada a *baseline* e falta de cronograma separado do método; testes registraram erros `HTTP 503`. | Inclusão obrigatória de **Hipótese Norteadora e *Baseline* Comparativo**; separação do cronograma em quatro etapas neutras; linguagem didática e incentivo a bases abertas (`P01–P03`); *retry* escalonado, *fallback* para `gemini-3.8-flash`, *cache* de PDF e persistência atômica. |

Fonte: Elaborado pelo autor (2026).

## 3.2 Delineamento Exploratório e Participantes

Adotou-se um **estudo exploratório intrassujeito** (*within-subject*, com registros antes e após o uso da ferramenta em grupo único), no qual cada estudante avalia sua autopercepção inicial antes da sessão e, ao final, reporta percepções de aceitação (TAM) e comentários abertos sobre a experiência (GIL, 2017; WAZLAWICK, 2014). Por se tratar de amostra por conveniência reduzida (`n = 14` válidos), **não se busca inferência populacional nem comprovação estatística**, mas sim evidências descritivas, estruturais e qualitativas sobre a utilidade e a viabilidade inicial do artefato (MARANGUNIĆ; GRANIĆ, 2015).

O público-alvo principal compreendeu graduandos do Centro de Informática da UFPE (Ciência da Computação, Engenharia da Computação, Sistemas de Informação e Inteligência Artificial), convidados via disciplina de Metodologia Científica e canais acadêmicos. Como tanto a entrevista socrática quanto a maior parte do acervo indexado no RAG cobrem metodologia científica geral (além de livros de Computação), o formulário permaneceu aberto à categoria *"Outro"* para explorar a extensibilidade interdisciplinar.

Sob o aspecto ético e de conformidade com a LGPD, a participação foi voluntária e precedida de termo de esclarecimento e consentimento. Solicitou-se um identificador (e-mail ou matrícula) exclusivamente para parear o formulário eletrônico aos registros do Firestore; na análise, os identificadores diretos foram descartados da base de trabalho e substituídos pelos códigos **pseudonimizados `P01` a `P16`**, garantindo divulgação agregada e **anonimizada**.

## 3.3 Variáveis Controladas e Protocolo de Coleta

Na abertura do formulário coletaram-se quatro variáveis de caracterização: (1) **curso de vínculo**; (2) **nível inicial de clareza sobre o tema** (*Nível 0*: página em branco; *Nível 1*: apenas grande área; *Nível 2*: assunto genérico; *Nível 3*: tema definido buscando método); (3) **principal obstáculo percebido**; e (4) **experiência prévia com pesquisa** (primeiro contato vs. PIBIC/PIBITI ou publicação). O protocolo ocorreu em três etapas sequenciais (Quadro 3.2).

**Quadro 3.2 – Protocolo e Instrumentos de Coleta em Três Etapas**

| Etapa | Instrumento / Ambiente | Dados Coletados | Escala / Natureza |
| :--- | :--- | :--- | :--- |
| **1. Diagnóstico Pré-Uso** | Formulário eletrônico (`8` itens) | `4` variáveis de perfil; autopercepção prévia (`PRE1–PRE3`); interesse inicial livre (*Ideia Inicial*). | Categórica; Likert `1–5`; texto breve. |
| **2. Interação com o Artefato** | Aplicação web (`app.py`) + Firestore | Escolhas por turno (botões `1–4` ou texto livre); Documento Estratégico gerado; consultas pós-estratégia ao RAG (`DIALOGO_ABERTO`). | Telemetria e *logs* completos. |
| **3. Pós-Uso e Aceitação** | Formulário eletrônico (`14` itens) | Identificador para pareamento; Ideação (`ID1–ID4`), Utilidade (`PU1–PU3`), Facilidade (`PEOU1–PEOU2`) e Rigor Percebido (`RAG1–RAG3`); *Relato Aberto Final*. | Likert `1–5` (`12` assertivas); texto livre. |

Fonte: Elaborado pelo autor (2026).

Ao todo, o questionário somou `22` questões (precedidas do termo de consentimento). Na Etapa 1, os itens `PRE1–PRE3` mediram autoconfiança inicial em transformar uma ideia em pergunta viável (`PRE1`), distinguir software de pesquisa científica (`PRE2`) e escolher método de validação (`PRE3`). Na Etapa 3, `PU` e `PEOU` foram adaptados do TAM (DAVIS, 1989).

## 3.4 Derivação do *Checklist* Estruturado de Completude (`E1–E5`)

Como a Etapa 1 do formulário solicitava apenas o registro breve de um interesse inicial — e não a redação de um pré-projeto completo —, não seria adequado pontuar as frases de entrada dos estudantes com uma rubrica de projeto científico. Assim, o *checklist* `E1–E5` foi concebido especificamente para **auditar a conformidade estrutural dos `14` Documentos Estratégicos gerados e salvos no Firestore**, avaliando o efeito das refatorações entre o Ciclo 2 Piloto e o Ciclo 3.

Os cinco critérios derivam dos requisitos mínimos que distinguem um plano de investigação científica de uma proposta puramente de engenharia de software, desdobrados em **`10` subindicadores binários objetivos** (problema, pergunta, hipótese, *baseline*, dados, métricas, riscos, mitigação, rota alternativa e cronograma separado). Optou-se pela classificação categórica (*Ausente*, *Parcial* ou *Completo*) em vez de nota subjetiva de `1` a `5` para reduzir arbitrariedade de avaliador único. O Quadro 3.3 apresenta cada critério e sua fundamentação teórica individual.

**Quadro 3.3 – *Checklist* Estruturado `E1–E5` e Fundamentação na Literatura**

| Elemento e Subindicadores | Ausente / Incipiente | Parcial | Completo / Conforme | Fundamentação na Literatura |
| :--- | :--- | :--- | :--- | :--- |
| **`E1`: Problema e Pergunta Norteadora** (problema + pergunta) | Tema amplo ou vago, sem delimitação de contexto nem recorte investigável. | Indica subárea ou tópico específico, sem formalizar pergunta de pesquisa. | Problema contextualizado e formalizado em pergunta norteadora investigável. | **Wazlawick (2014); Berndtsson et al. (2008):** pesquisa em Computação exige lacuna investigável delimitada. |
| **`E2`: Hipótese e *Baseline* Comparativo** (hipótese + *baseline*) | Descreve apenas produto/sistema, sem hipótese nem referência comparativa. | Apresenta apenas hipótese ou apenas *baseline* isoladamente. | Hipótese falseável explicitamente associada a um *baseline* comparativo. | **Wazlawick (2014); Gil (2017):** falseabilidade e termo de comparação distinguem ciência de desenvolvimento. |
| **`E3`: Delineamento, Dados e Métricas** (dados + métricas) | Não especifica método de validação, fontes de dados nem métricas. | Cita técnica ou base geral sem detalhar protocolo ou métricas. | Protocolo estruturado indicando fontes de dados, etapas e métricas de avaliação. | **Berndtsson et al. (2008); Wazlawick (2014):** operacionalização verificável de como testar a hipótese. |
| **`E4`: Riscos, Mitigação e Rota Alternativa** (riscos + mitigação + Caminho B) | Não antecipa gargalos nem apresenta alternativa metodológica. | Menciona riscos ou alternativa de modo genérico, sem mitigação. | Antecipa riscos reais com mitigação concreta e rota alternativa (Caminho B). | **Berndtsson et al. (2008); Dugan Jr. e Polanski (2006):** exequibilidade diante de restrições de tempo/dados. |
| **`E5`: Separação Método vs. Cronograma** (cronograma separado) | Cronograma ausente ou revisão/tarefas misturadas dentro do método. | Cronograma implícito, sem separação explícita em etapas. | Cronograma organizado em etapas próprias e desacoplado do método científico. | **Wazlawick (2014); Prodanov e Freitas (2013):** evita confundir cronograma e revisão bibliográfica com método. |

Fonte: Elaborado pelo autor (2026).

Conforme delimitado na Seção 1.2, esse *checklist* verifica presença estrutural no documento mediado pelo agente — não mérito científico original nem aprendizagem autônoma retida.

## 3.5 Procedimentos de Análise e Ameaças à Validade

Os dados foram consolidados via *scripts* em Python cruzando o CSV do Google Forms com as coleções `conversas` e `mensagens` do Firestore (mantendo a coleção opcional `feedbacks` em separado).

**Justificativa da abordagem descritiva e qualitativa (sem inferência estatística):** diante de uma amostra exploratória reduzida e não probabilística por conveniência (`n = 14`), sem grupo de controle externo, heterogênea entre ciclos da DSR e insuficiente tanto para aproximações normais/paramétricas (limiar prático do Teorema Central do Limite, `n < 30`) quanto para modelagem estrutural do TAM (MARANGUNIĆ; GRANIĆ, 2015), **optou-se deliberadamente por análise descritiva e qualitativa, sem inferência populacional nem alegação de significância estatística** (como `p`-valores). Em alinhamento a estudos-piloto e exploratórios relatados na literatura de TAM em Engenharia de Software (`n = 13`; HAPPE et al., 2026) e de IHC (*CoQuest* e *IdeaSynth*; LIU, Y. et al., 2024; PU et al., 2025), a análise estruturou-se em quatro frentes:

1. **Estatística descritiva do questionário (`PRE1–3`, `ID`, `PU`, `PEOU`, `RAG`):** contagem absoluta, percentual de concordância (notas `4` e `5`), mediana, amplitude interquartil (IQR) e média/desvio-padrão descritivos (incluídos por convenção da literatura TAM; DAVIS, 1989);
2. **Auditoria estrutural e evidência textual (`E1–E5`):** verificação dos `10` subindicadores nos `14` documentos do Firestore, comparando Ciclo 2 (`n = 4`) vs. Ciclo 3 (`n = 10`) com inspeção de trechos reais;
3. **Telemetria comportamental e avaliação qualitativa real do RAG:** contagem de turnos, cliques nos botões vs. texto livre, taxa real de acionamento do RAG no `DIALOGO_ABERTO` e **auditoria qualitativa integral das quatro interações reais registradas** (`P01`, `P04`, `P10`), verificando pertinência temática, ancoragem nos manuais e eventuais imprecisões ou alucinações;
4. **Análise temática qualitativa dos relatos abertos:** categorização dos comentários do *Relato Aberto Final* (`n = 14`).

Reconhecem-se quatro ameaças principais à validade:

* **Validade interna:** ausência de grupo de controle externo e mistura de duas versões da DSR (`4` sessões no Ciclo 2 e `10` no Ciclo 3), mitigada pela estratificação explícita por ciclo;
* **Viés de autorrelato e escopo de `E1–E5`:** possível cordialidade nas notas e efeito halo sobre `RAG1–RAG3` (por ausência de alternativa *"Não utilizei"*), contrabalançados pela pseudonimização, pela triangulação com os *logs* do Firestore e pela delimitação honesta do escopo do *checklist*;
* **Validade de construção:** uso de identificação sem senha no pareamento (mitigado por regra estrita que manteve apenas sessões completas com Documento Estratégico gerado);
* **Validade externa:** amostra reduzida por conveniência (`n = 14`) e concentrada na UFPE, restringindo a interpretação ao caráter exploratório e sem generalização populacional.

## Referências Bibliográficas Citadas neste Capítulo

BERNDTSSON, Mikael et al. **Thesis Projects**: A Guide for Students in Computer Science and Information Systems. 2. ed. London: Springer, 2008.

DAVIS, Fred D. Perceived Usefulness, Perceived Ease of Use, and User Acceptance of Information Technology. **MIS Quarterly**, v. 13, n. 3, p. 319-340, 1989.

DUGAN JR., Robert F.; POLANSKI, Virginia G. Writing for Computer Science: A Taxonomy of Writing Tasks and General Advice. **Journal of Computing Sciences in Colleges**, v. 21, n. 6, p. 191-203, 2006.

GIL, Antonio Carlos. **Como Elaborar Projetos de Pesquisa**. 6. ed. São Paulo: Atlas, 2017.

HAPPE, Lucia et al. An Experience Report on a Pedagogically Controlled, Curriculum-Constrained AI Tutor for SE Education. In: **Proceedings of the IEEE/ACM 48th International Conference on Software Engineering: Companion Proceedings (ICSE-Companion — SEET)**. New York: ACM, p. 312-322, 2026. DOI: 10.1145/3786580.3786947.

HEVNER, Alan R. et al. Design Science in Information Systems Research. **MIS Quarterly**, v. 28, n. 1, p. 75-105, 2004.

LIU, Yiren et al. CoQuest: Exploring Research Question Co-Creation with an LLM-based Agent. In: **Proceedings of the 2024 CHI Conference on Human Factors in Computing Systems (CHI 2024)**. New York: ACM, 2024. DOI: 10.1145/3613904.3642698.

MARANGUNIĆ, Nikola; GRANIĆ, Andrina. Technology acceptance model: a literature review from 1986 to 2013. **Universal Access in the Information Society**, v. 14, p. 81-95, 2015. DOI: 10.1007/s10209-014-0348-1.

PRODANOV, Cleber Cristiano; FREITAS, Ernani Cesar de. **Metodologia do Trabalho Científico**: Métodos e Técnicas da Pesquisa e do Trabalho Acadêmico. 2. ed. Novo Hamburgo: Feevale, 2013.

PU, Kevin et al. IdeaSynth: Iterative Research Idea Development Through Evolving and Composing Idea Facets with Literature-Grounded Feedback. In: **Proceedings of the 2025 CHI Conference on Human Factors in Computing Systems (CHI 2025)**. New York: ACM, 2025. DOI: 10.1145/3706598.3714057.

VAISHNAVI, Vijay K.; KUECHLER, William. **Design Science Research Methods and Patterns**: Innovating Information and Communication Technology. 2. ed. Boca Raton: CRC Press, 2015.

WAZLAWICK, Raul Sidnei. **Metodologia de Pesquisa para Ciência da Computação**. 2. ed. Rio de Janeiro: Elsevier / Campus, 2014.
