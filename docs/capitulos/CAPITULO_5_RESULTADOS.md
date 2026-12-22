# 5 AVALIAÇÃO EMPÍRICA E ANÁLISE DE RESULTADOS

Este capítulo apresenta os resultados do **estudo exploratório descritivo e qualitativo** conduzido entre `28/10/2026` e `11/12/2026` com estudantes de graduação. Em alinhamento à Seção 3.5 — diante de amostra reduzida por conveniência (`n = 14`), sem grupo de controle externo e insuficiente para aproximações normais/paramétricas (`n < 30`) ou modelagem estrutural do TAM —, **não são aplicados testes de hipótese nem feitas alegações de significância estatística**; as evidências apoiam-se em estatísticas descritivas do TAM, auditoria estrutural `E1–E5` com excertos reais dos Ciclos 2 e 3, telemetria no Firestore, análise qualitativa das quatro consultas reais ao RAG e categorização dos relatos abertos.

## 5.1 Funil de Triagem e Perfil da Amostra

Foram registradas **`16` submissões** no formulário eletrônico. Ao auditar o pareamento com os registros do Firestore, exigiu-se conclusão efetiva da sessão com Documento Estratégico gerado: **`P06`** não apresentou registro de conversa no banco e **`P14`** encerrou após duas mensagens sem gerar o documento (mesmo atribuindo nota `5` a `PU1` e `RAG1–RAG3`). Excluídos esses dois casos (`12,5%`), obteve-se a amostra válida final de **`n = 14` participantes (`87,5%`)**, pseudonimizados como `P01–P16` (excluídos `P06` e `P14`). *(Como verificação descritiva, reincluir `P06` e `P14` mantém todas as dimensões pós-uso com médias entre `4,34` e `4,56` e medianas `5,0`, indicando estabilidade do padrão observado.)*

**Figura 5.1 – Perfil da Amostra Válida (`n = 14`): Nível Inicial de Clareza e Curso de Vínculo**

![Funil de Triagem e Caracterização da Amostra](../figuras/fig5_1_perfil_amostra.png)

Fonte: Elaborado pelo autor a partir dos registros válidos Formulário × Firestore (2026).

Conforme a Figura 5.1, **`71,4%` (`10/14`) iniciaram em bloqueio temático severo**: `35,7%` (`5/14`) no *Nível 0* (página em branco) e `35,7%` (`5/14`) no *Nível 1* (apenas grande área). Os demais dividiram-se entre *Nível 2* (`14,3%`; `2/14`) e *Nível 3* (`14,3%`; `2/14`).

Quanto à formação, `10` participantes (`71,4%`) eram de **Computação** (`9` Ciência da Computação e `1` Engenharia da Computação) e `4` (`28,6%`) de **outros cursos** (`Engenharia Civil`, `Biomedicina`, `Enfermagem` e `Odontologia`). Pelos domínios de e-mail usados no pareamento, `12/14` (`85,7%`) pertenciam à UFPE (`10` ao domínio `@cin.ufpe.br`). Em relação à experiência prévia, `10` (`71,4%`) possuíam vivência em PIBIC/PIBITI ou publicação e `4` (`28,6%`) estavam no primeiro contato com pesquisa. Os principais obstáculos declarados foram: não saber identificar um tema viável (`50,0%`; `7/14`), escolher entre muitos interesses (`28,6%`; `4/14`), desconhecimento de lacunas abertas (`14,3%`; `2/14`) e confusão entre software e pesquisa (`7,1%`; `1/14`).

## 5.2 Percepção Descritiva e Aceitação Tecnológica (TAM)

A Tabela 5.1 sintetiza as medidas descritivas das assertivas pré-uso (`PRE1–PRE3`) e dos quatro blocos pós-uso (`ID`, `PU`, `PEOU` e `RAG`). Por convenção consolidada da literatura TAM (DAVIS, 1989; MARANGUNIĆ; GRANIĆ, 2015), reportam-se média e desvio-padrão descritivos junto a mediana, amplitude interquartil (IQR) e percentual de concordância (notas `4` ou `5`).

**Tabela 5.1 – Estatísticas Descritivas por Item e por Bloco (Escala Likert 1–5, `n = 14`)**

| Código | Dimensão / Item Avaliado | Média | DP | Mediana | IQR | Concordância (`≥ 4`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pré – `PRE1`** | Transformar ideia em pergunta científica viável | 2,57 | 1,09 | 3,0 | 1,00 | 21,4% |
| **Pré – `PRE2`** | Distinguir software de pesquisa científica | 2,64 | 0,93 | 2,5 | 1,00 | 21,4% |
| **Pré – `PRE3`** | Escolher metodologia de validação adequada | 2,50 | 1,34 | 2,0 | 2,50 | 28,6% |
| **`ID1`** | Ajudou a sair do zero e encontrar tema viável | 4,57 | 0,51 | 5,0 | 1,00 | **100,0%** |
| **`ID2`** | Perguntas graduais com 4 opções sem sobrecarga | 4,71 | 0,61 | 5,0 | 0,00 | 92,9% |
| **`ID3`** | Ampliou possibilidades não pensadas sozinho | 4,50 | 0,85 | 5,0 | 1,00 | 92,9% |
| **`ID4`** | Clareza pós-uso: software vs. pesquisa | 4,07 | 0,83 | 4,0 | 1,75 | 71,4% |
| **Bloco `ID`** | **Ideação e Desbloqueio (`56` respostas)** | **4,46** | **0,74** | **5,0** | **1,00** | **89,3%** |
| **`PU1`** | PDF deu base sólida para discutir com orientador | 4,36 | 0,74 | 4,5 | 1,00 | 85,7% |
| **`PU2`** | Pergunta e métodos deram segurança nos próximos passos | 4,64 | 0,50 | 5,0 | 1,00 | **100,0%** |
| **`PU3`** | Reduziu tempo e ansiedade na definição do tema | 4,64 | 0,84 | 5,0 | 0,00 | 92,9% |
| **Bloco `PU`** | **Utilidade Percebida – TAM (`42` respostas)** | **4,55** | **0,71** | **5,0** | **1,00** | **92,9%** |
| **`PEOU1`** | Interface simples, intuitiva e rápida | 4,79 | 0,58 | 5,0 | 0,00 | 92,9% |
| **`PEOU2`** | Tempo de resposta adequado | 4,50 | 0,76 | 5,0 | 1,00 | 85,7% |
| **Bloco `PEOU`** | **Facilidade de Uso – TAM (`28` respostas)** | **4,64** | **0,68** | **5,0** | **0,25** | **89,3%** |
| **`RAG1`** | Citação dos manuais aumentou confiança | 4,43 | 0,65 | 4,5 | 1,00 | 92,9% |
| **`RAG2`** | Explicações fundamentadas, sem superficialidade | 4,64 | 0,50 | 5,0 | 1,00 | **100,0%** |
| **`RAG3`** | Orientações esclareceram como validar a pesquisa | 4,64 | 0,63 | 5,0 | 0,75 | 92,9% |
| **Bloco `RAG`** | **Rigor Percebido (`42` respostas)** | **4,57** | **0,59** | **5,0** | **1,00** | **95,2%** |

Fonte: Elaborado pelo autor (`n = 14`, 2026). Nota: o bloco `RAG` reflete rigor percebido geral e é desagregado pelo uso efetivo na Seção 5.5.1.

Antes do uso, os três indicadores situaram-se abaixo do ponto neutro (`2,50` a `2,64`, apenas `21,4%–28,6%` de concordância). Após a sessão, todas as dimensões atingiram mediana `5,0`, médias descritivas entre `4,46` e `4,64` e concordância entre `89,3%` e `95,2%` (Figura 5.2). Não houve nenhuma resposta de discordância (`1` ou `2`) nos blocos `PEOU` e `RAG`.

**Figura 5.2 – Comparação Descritiva Pré → Pós por Par Alinhado e Distribuição Percentual Likert (`n = 14`)**

![Comparação Descritiva Pré vs. Pós e Distribuição Likert](../figuras/fig5_2_pre_vs_pos_likert.png)

Fonte: Elaborado pelo autor (`n = 14`, 2026). Nota: análise exclusivamente descritiva (sem testes inferenciais). Fatias `< 8%` omitidas no Painel (b) por legibilidade: `ID` (Discorda `1,8%`), `PU` (Discorda `2,4%`, Neutro `4,8%`), `RAG` (Neutro `4,8%`).

O Painel (a) ilustra diferenças descritivas positivas em três pares alinhados — diferenciando o par direto `PRE2 → ID4` (`2,64 → 4,07`; `Δ = +1,43`), que preserva formulação conceitual equivalente antes e depois da interação, dos *proxies* conceituais `PRE1 → ID1` (`2,57 → 4,57`; `Δ = +2,00`) e `PRE3 → PU2` (`2,50 → 4,64`; `Δ = +2,14`), que aproximam autoeficácia prévia geral do suporte percebido do artefato. Ainda assim, `ID4` (`4,07`) registrou o menor índice pós-uso (`4` notas neutras, `3` em Computação), indicando que distinguir engenharia de software de investigação científica (WAZLAWICK, 2014) exige amadurecimento contínuo além de uma sessão introdutória. Já `PEOU2` (`4,50`; `85,7%`) pode refletir eventuais latências em nuvem sob picos de carga (`HTTP 503`) e retentativas de *fallback*.

## 5.3 Auditoria Estrutural `E1–E5` e Evidência Real entre Ciclos DSR

Aplicou-se o *checklist* `E1–E5` (Quadro 3.3, com `10` subindicadores binários) exclusivamente aos **`14` Documentos Estratégicos válidos** no Firestore (para `P02`, considerou-se sua primeira sessão concluída, `8.425` caracteres). A Tabela 5.2 compara o **Ciclo 2 Piloto (`n = 4`)** contra o **Ciclo 3 (`n = 10`)**.

**Tabela 5.2 – Verificação Estrutural dos Documentos Estratégicos por Ciclo DSR (`n = 14`)**

| Elemento Estrutural (Quadro 3.3) | Ciclo 2 Piloto (`n = 4`) | Ciclo 3 Ampliado (`n = 10`) | Agregado (`n = 14`) |
| :--- | :---: | :---: | :---: |
| **`E1` – Problema e Pergunta Norteadora** | 4/4 (100,0%) | 10/10 (100,0%) | 14/14 (100,0%) |
| **`E2` – Hipótese e *Baseline* Comparativo** | 0/4 (0,0%)* | 10/10 (100,0%) | 10/14 (71,4%) |
| **`E3` – Delineamento, Dados e Métricas** | 4/4 (100,0%) | 10/10 (100,0%) | 14/14 (100,0%) |
| **`E4` – Riscos, Mitigação e Rota Alternativa** | 4/4 (100,0%) | 10/10 (100,0%) | 14/14 (100,0%) |
| **`E5` – Separação Método vs. Cronograma** | 1/4 (25,0%)** | 10/10 (100,0%) | 11/14 (78,6%) |
| **Conformidade Integral (`5/5` completos)** | **0/4 (0,0%)** | **10/10 (100,0%)** | **10/14 (71,4%)** |

Fonte: Elaborado pelo autor a partir dos `14` Documentos Estratégicos no Firestore (2026). `*`No Piloto, `3` documentos apresentaram `E2` parcial (`P01` e `P04`: apenas referência indireta a *benchmark* no Caminho B, sem campo de hipótese nem *baseline* explícito no Caminho A; `P02`: apenas hipótese/premissa) e `P03` não apresentou nenhum dos dois em campo dedicado. `**`No Piloto, `P01`, `P02` e `P04` não separaram seção de cronograma (`E5` ausente).

### 5.3.1 Diagnóstico Granular e Evidência Textual Direta

A inspeção dos `10` subindicadores revela exatamente por que nenhum documento do Piloto (`P01–P04`, média `7.680` caracteres) alcançou `5/5`:
* **`P01` (`6.159` caracteres) e `P04` (`8.420` caracteres):** cumpriam problema, pergunta, dados, métricas, riscos, mitigação e Caminho B (com menção a *benchmark* apenas nessa rota alternativa), mas **omitiam campo estruturado de hipótese e *baseline* explícito no Caminho A** e **não possuíam seção de cronograma**;
* **`P02` (`8.425` caracteres):** trazia hipótese/premissa, mas **sem *baseline* comparativo** e **sem seção de cronograma**;
* **`P03` (`7.714` caracteres):** continha menção a cronograma de `12` meses, mas **sem hipótese nem *baseline* explícito**.

No Ciclo 3 (`P05`, `P07–P13`, `P15–P16`), após a refatoração do *template*, **`10/10` documentos atenderam a todos os `10` subindicadores (`100,0%`)**, elevando a extensão média para **`10.269` caracteres (`+33,7%`; média global `9.529`)** — acréscimo decorrente das novas seções obrigatórias, não de verbosidade genérica. O Quadro 5.1 contrasta excertos reais diretamente extraídos do Firestore.

**Quadro 5.1 – Evidência Textual Comparativa entre Ciclo 2 Piloto e Ciclo 3**

| Critério | Excerto Real — Ciclo 2 Piloto | Excerto Real — Ciclo 3 (Refatorado) |
| :--- | :--- | :--- |
| **`E2` (Hipótese + *Baseline*)** | **`P01` (`6.159` caracteres):** lista *Descrição da Proposta* e objetivos no Caminho A (*RSL com PRISMA*), **sem campo estruturado de hipótese nem *baseline* explícito** (citando *benchmark* apenas no Caminho B em Docker). | **`P05` (Eng. Civil, `10.140` caracteres):** *"Hipótese: É possível alcançar conformidade parcial superior a 80% nos quesitos críticos de acessibilidade [...] por meio de soluções reversíveis [...]. Baseline: O estado da arte em reformas de acessibilidade sem planejamento integrado..."* |
| **`E5` (Método vs. Cronograma)** | **`P01` / `P02` / `P04`:** o documento encerra em *"## 3. Recomendações Metodológicas e Próximos Passos"* misturando *"Passo 1 (Revisão Bibliográfica)"* e preparo técnico, **sem seção `## 4. Cronograma`**. | **`P11` (CC, `12.189` caracteres):** traz `Delineamento Metodológico e Dados` isolado e cria *"## 4. Cronograma Estimado de Execução por Etapas"* (`Etapa 1`: Meses 1–2; `Etapa 2`: Meses 3–4; `Etapa 3`: Meses 5–6; `Etapa 4`: Meses 7–8). |

Fonte: Elaborado pelo autor a partir dos registros do Firestore (2026).

Como ilustração qualitativa da transição entre o interesse inicial declarado na Etapa 1 e o plano estruturado gerado (sem atribuir nota ao texto breve do aluno), o Quadro 5.2 exibe sete casos representativos.

**Quadro 5.2 – Exemplos Qualitativos de Evolução Temática (`Interesse Inicial → Documento Estratégico`)**

| ID | Curso / Nível | Interesse Inicial Declarado | Delimitação Consolidada no Documento Estratégico | *Checklist* |
| :--- | :--- | :--- | :--- | :---: |
| **`P01`** | CC (`Nível 1`) | *"Banco de dados"* | Perdas semânticas e integridade referencial na migração SQL → NoSQL (colunas largas) via RSL/PRISMA e alternativa em Docker. | Ciclo 2 (`3/5`) |
| **`P05`** | Eng. Civil (`Nível 0`) | *"Acessibilidade"* | Acessibilidade universal (ABNT NBR 9050) vs. preservação patrimonial em edifícios públicos, com Estudo de Caso e estimativa paramétrica. | Ciclo 3 (`5/5`) |
| **`P08`** | Biomedicina (`Nível 0`) | *"Sim."* (interpretou a pergunta aberta como dicotômica) | Eficácia comparativa do canabidiol *versus* agonistas inversos na obesidade induzida via Revisão Sistemática/metanálise. | Ciclo 3 (`5/5`) |
| **`P11`** | CC (`Nível 0`) | *"Área de dados"* | Modelo dimensional (*Bottom-Up* de Kimball) para dados institucionais da UFPE sob DSR e alternativa *Top-Down* (Inmon). | Ciclo 3 (`5/5`) |
| **`P13`** | CC (`Nível 0`) | *"Ainda não"* | Infraestrutura tecnológica escolar e proficiência de curadoria crítica digital no ensino fundamental via Estudo de Caso. | Ciclo 3 (`5/5`) |
| **`P15`** | Enfermagem (`Nível 2`) | *"Vestígios forenses"* | Análise curricular comparada de preservação de cena de crime em academias policiais brasileiras vs. padrões internacionais. | Ciclo 3 (`5/5`) |
| **`P16`** | Odontologia (`Nível 0`) | *"Periodontia"* | Influência do tecido queratinizado em coroas anguladas (`> 30°`) via estudo clínico transversal e regressão logística. | Ciclo 3 (`5/5`) |

Fonte: Elaborado pelo autor a partir de Formulário × Firestore (2026). Nota: `CC` = Ciência da Computação.

## 5.4 Estratificações Descritivas e Extensibilidade Interdisciplinar

A Tabela 5.3 detalha as médias descritivas por perfil e ciclo da DSR, resumidas visualmente no Painel (a) da Figura 5.3.

**Tabela 5.3 – Médias Descritivas Pré-Uso e Pós-Uso por Estrato (`n = 14`)**

| Estrato Analítico | `n` | Pré-Uso | Ideação (`ID`) | Utilidade (`PU`) | Facilidade (`PEOU`) | Rigor Perc. (`RAG`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Computação (CC + EC)** | 10 | 2,43 | 4,35 | 4,50 | 4,60 | 4,57 |
| **Outros Cursos** | 4 | 2,92 | 4,75 | 4,67 | 4,75 | 4,58 |
| **Com Experiência Prévia** | 10 | 2,70 | 4,55 | 4,63 | 4,50 | 4,60 |
| **Primeiro Contato** | 4 | 2,25 | 4,25 | 4,33 | 5,00 | 4,50 |
| **`Nível 0` (página em branco)** | 5 | 2,33 | 4,65 | 4,60 | 4,60 | 4,47 |
| **`Nível 1` (apenas grande área)** | 5 | 2,53 | 4,25 | 4,47 | 4,70 | 4,47 |
| **`Nível 2` (assunto genérico)** | 2 | 3,33 | 4,75 | 4,83 | 4,25 | 5,00 |
| **`Nível 3` (tema definido)** | 2 | 2,50 | 4,25 | 4,33 | 5,00 | 4,67 |
| **Ciclo 2 Piloto (Out/2026)** | 4 | 2,42 | 4,25 | 4,42 | 4,75 | 4,42 |
| **Ciclo 3 Ampliado (Nov–Dez/2026)** | 10 | 2,63 | 4,55 | 4,60 | 4,60 | 4,63 |

Fonte: Elaborado pelo autor (`n = 14`, 2026). Nota: `CC` = Ciência da Computação; `EC` = Engenharia da Computação.

**Figura 5.3 – Extensibilidade Interdisciplinar e Telemetria de Interação no Firestore (`n = 14`)**

![Extensibilidade Interdisciplinar e Telemetria no Firestore](../figuras/fig5_3_estratificacao_e_telemetria.png)

Fonte: Elaborado pelo autor a partir de Formulário × Firestore (2026). Nota: Painel (b) considera o total acumulado de turnos por participante (`n = 14`), somando as duas sessões concluídas de `P02`.

Observam-se três padrões descritivos: (i) **extensibilidade interdisciplinar** — restringindo à mesma versão do Ciclo 3 para evitar viés de versão, os `4` estudantes de outros cursos e os `6` de Computação atingiram `100%` (`5/5`) no *checklist* `E1–E5`, com médias próximas (`Outros`: `ID = 4,75`, `PU = 4,67`, `PEOU = 4,75`, `RAG = 4,58` vs. `Computação`: `ID = 4,42`, `PU = 4,56`, `PEOU = 4,50`, `RAG = 4,67`); (ii) **função diferenciada por nível** — alunos em `Nível 0` reportaram forte ganho de ideação (`ID = 4,65`), enquanto `Nível 3` valorizou validação metodológica (`PU2 = 5`); e (iii) **evolução Ciclo 2 → Ciclo 3** em `ID` (`4,25 → 4,55`) e `PU` (`4,42 → 4,60`).

## 5.5 Telemetria no Firestore e Avaliação Qualitativa Real do RAG

Nas `15` sessões concluídas (`P02` gerou dois documentos), contabilizaram-se **`211` interações** na fase `COLETA`: **`191` cliques nos botões `1–4` (`90,5%`)** contra **`20` respostas em texto livre (`9,5%`)**. Considerando o total acumulado por participante (`n = 14`, somando as duas sessões de `P02`), a mediana foi de **`10,0` turnos** (`IQR = 15,75`; `Q1 = 5,25`, `Q3 = 21,00`; média `15,1 ± 15,7`; mín. `2`, máx. `62`). O *outlier* **`P01` (`62` turnos = `29,4%` do total, compostos por `60` cliques em botões e `2` entradas livres)** e `P12` (`26`) decorreram do encerramento exclusivamente manual sem barra de progresso. Mesmo removendo `P01`, a adesão aos botões mantém-se em **`87,9%` (`131/149`)**, confirmando a preferência pelo baixo atrito cognitivo. Adicionalmente, a coleção opcional `feedbacks` registrou **`5` avaliações rápidas** durante o período de coleta (`28/10–11/12/2026`), todas com campo `utilidade = "bom"` (`4` provenientes de participantes válidos em `n = 14` e `1` de sessão não pareada).

### 5.5.1 Auditoria Qualitativa das Quatro Interações Reais de RAG (`DIALOGO_ABERTO`)

O cruzamento do Firestore revelou que apenas **`3/14` participantes (`21,4%` — `P01`, `P04` e `P10`)** formularam dúvidas após a emissão do PDF, somando **`4` perguntas reais** atendidas pelo RAG (`k = 3`). O Quadro 5.3 audita qualitativamente cada interação.

**Quadro 5.3 – Auditoria Qualitativa das Quatro Interações Reais com RAG (`DIALOGO_ABERTO`)**

| ID / Pergunta Real | Conceitos / Autores Recuperados | Avaliação de Pertinência e Fidelidade | Limitações / Deslizes Observados |
| :--- | :--- | :--- | :--- |
| **`P01` (P1):** *"Qual cronograma base posso adotar?"* | Princípio de execução simultânea e planejamento temporal (PRODANOV; FREITAS, 2013; SOUZA et al., manual da Fundação Liberato, integrante do acervo indexado) | **Alta pertinência:** cronograma de `12` meses em tabela integrando Caminho A (RSL/PRISMA) e Caminho B (Docker) sem deixar redação para o fim. | Fundiu duas obras distintas recuperadas juntas no `k = 3` em uma única atribuição híbrida (*"Prodanov, Freitas e Souza"*) e assumiu horizonte de `12` meses (perguntando ao final se seria TCC de `6` meses). |
| **`P01` (P2):** *"Quais os maiores riscos do caminho A?"* | Viés de publicação (*Funnel Plot*, Egger), seleção (*Kappa*), heterogeneidade (I²) e uso crítico de IA (*human-in-the-loop*) | **Excelente rigor técnico:** articulou riscos clássicos de metanálise com cuidados contra alucinação algorítmica presentes nos guias de IA indexados (*Agentes Inteligentes e Curadoria da Pesquisa Acadêmica*, UERJ/Aplicom, integrante do acervo indexado). | Não exibiu lista formal de referências ABNT ao final (diferente de um modo estrito com citação automática). |
| **`P04` (P1):** *"Quais as principais diferenças no resultado final [...] caminho a e caminho b?"* | Distinção de contribuição científica, métricas e validação (WAZLAWICK, 2014) | **Alta pertinência:** contrastou estudo de caso aplicado (`Precision/Recall/F1` + validação qualitativa) vs. *benchmark* sob estresse (`ROC-AUC`, *throughput*). | Resposta didática e fiel ao documento do aluno; sem citação formal completa (ano/obra) no rodapé. |
| **`P10` (P1):** *"Agora, me de o passo a passo para realizar a pesquisa"* | Busca bibliográfica por abrangência/profundidade, *snowballing* e triagem em funil (TRAINA; TRAINA JR., 2009) | **Alta pertinência:** organizou `5` etapas acionáveis (*strings* em bases científicas, *baseline*, coleta reprodutível, confronto com hipótese e escrita). | Pequeno deslize de formatação Markdown (asteriscos mal fechados na palavra "Estado da Arte") e ausência de referência ABNT formal ao final. |

Fonte: Elaborado pelo autor a partir dos registros reais do Firestore (2026). Nota: manuais citados sem entrada nas Referências integram o acervo de `21` obras indexadas no ChromaDB (listado em `services/ai_service.py` no repositório público).

Nas quatro interações reais não ocorreram alucinações graves nem invenção de métodos incompatíveis com o tema do estudante; em todos os casos o RAG recuperou princípios metodológicos coerentes de autores reais da base de `21` obras, embora com citações narrativas (sem bloco ABNT formal) e a fusão de autoria em `P01 (P1)` entre duas obras co-recuperadas.

**Transparência sobre o efeito halo em `RAG1–RAG3`:** os `3` usuários reais do RAG tiveram média descritiva **`4,56`** (`RAG1 = 4,33`, `RAG2 = 4,67`, `RAG3 = 4,67`), praticamente idêntica à dos `11` não usuários (**`4,58`**; `RAG1 = 4,45`, `RAG2 = 4,64`, `RAG3 = 4,64`). Isso ocorreu por dois fatores combinados: (1) ausência de alternativa *"Não utilizei"* nas questões obrigatórias `RAG1–RAG3`; e (2) **efeito halo**, em que a satisfação com a clareza técnica do PDF gerado estendeu-se aos itens de rigor metodológico. Assim, `RAG1–RAG3` não devem ser lidos como prova de uso amplo do RAG, mas como percepção geral de rigor da sessão.

## 5.6 Análise Qualitativa dos Relatos Abertos

Os comentários do *Relato Aberto Final* (`n = 14`, categorias não mutuamente exclusivas) concentraram-se em quatro núcleos:

1. **Superação da página em branco e clareza de execução (`10/14` — `P01, P02, P04, P05, P07, P09, P11, P13, P15, P16`):** os participantes destacaram a transformação de ideias vagas em caminhos exequíveis (*"trouxe muitas opções interessantes e que tornaram a ideia inicial muito mais executável"*, `P16`; *"deu ideias que não pensava em ter e foi afunilando meus interesses"*, `P07`; *"te dá um norte e te ajuda a expandir mais sobre toda a temática"*, `P15`; *"consegue guiar bem pra quem não sabe o que fazer"*, `P05`);
2. **Validação de hipótese prévia (`1/14` — `P12`):** coerente com `Nível 3` (*"Ajudou muito. Validou a minha hipótese inicial"*);
3. **Aplicabilidade interdisciplinar (`1/14` explícito + `4` PDFs externos):** `P08` apontou tratar-se de *"uma excelente ferramenta que pode ser empregada nas mais variadas áreas de conhecimento"*;
4. ***Feedbacks* evolutivos (`5/14` — `P01, P02, P03, P10, P13`):** três pedidos do Piloto foram atendidos no Ciclo 3 (cronograma por `P01`, linguagem acessível por `P02` e orientação a bases abertas por `P03`), enquanto duas demandas seguem como trabalhos futuros — barra de progresso (`P13`) e opção de debate mais aberto (`P10`).

## Referências Bibliográficas Citadas neste Capítulo

DAVIS, Fred D. Perceived Usefulness, Perceived Ease of Use, and User Acceptance of Information Technology. **MIS Quarterly**, v. 13, n. 3, p. 319-340, 1989.

MARANGUNIĆ, Nikola; GRANIĆ, Andrina. Technology acceptance model: a literature review from 1986 to 2013. **Universal Access in the Information Society**, v. 14, p. 81-95, 2015. DOI: 10.1007/s10209-014-0348-1.

WAZLAWICK, Raul Sidnei. **Metodologia de Pesquisa para Ciência da Computação**. 2. ed. Rio de Janeiro: Elsevier / Campus, 2014.
