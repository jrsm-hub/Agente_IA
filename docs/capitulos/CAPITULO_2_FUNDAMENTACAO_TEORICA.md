# 2 FUNDAMENTAÇÃO TEÓRICA E TRABALHOS RELACIONADOS

Este capítulo apresenta o referencial teórico que fundamenta o projeto, a implementação e a avaliação do agente inteligente híbrido proposto nesta pesquisa, bem como o levantamento e a análise crítica de trabalhos correlatos recentes. Inicialmente, discutem-se os avanços dos Modelos de Linguagem de Grande Escala e suas vulnerabilidades epistemológicas em contextos científicos, com destaque para o fenômeno das alucinações e a distração por contextos irrelevantes. Em seguida, detalham-se os fundamentos da Geração Aumentada por Recuperação (RAG) e os princípios do questionamento socrático articulados aos desafios da metodologia científica na área de Computação. Apresentam-se ainda o paradigma metodológico da *Design Science Research* (DSR) e o Modelo de Aceitação Tecnológica (TAM). Por fim, examinam-se sete estudos recentes (2024–2026) em tutoria inteligente, *chatbots* baseados em RAG e apoio automatizado à pesquisa, culminando em um quadro comparativo que evidencia a lacuna endereçada por este trabalho.

## 2.1 Modelos de Linguagem de Grande Escala e o Problema das Alucinações

A consolidação contemporânea do processamento de linguagem natural decorre diretamente da introdução da arquitetura *Transformer*, proposta por Vaswani et al. (2017). Ao substituir estruturas recorrentes e convolucionais por mecanismos de autoatenção (*self-attention*), o modelo passou a capturar dependências semânticas e sintáticas de longo alcance em paralelo, viabilizando o treinamento de redes neurais em escalas massivas de dados textuais (VASWANI et al., 2017). Sobre essa base arquitetural, Brown et al. (2020) demonstraram que o escalonamento de parâmetros e do *corpus* de pré-treinamento confere aos Modelos de Linguagem de Grande Escala (*Large Language Models* – LLMs) a capacidade de aprendizado em contexto (*in-context learning* e *few-shot*), permitindo que um único modelo execute tarefas complexas de síntese, raciocínio e diálogo instrucional a partir de comandos em linguagem natural (*prompts*), sem necessidade de reajustes específicos de pesos.

Contudo, apesar da fluência linguística e da amplitude do conhecimento paramétrico armazenado, os LLMs de propósito geral apresentam limitações críticas quando empregados em domínios que exigem rigor normativo e precisão factual, como a orientação de pesquisas científicas. Conforme sistematizado por Ji et al. (2023), esses modelos são intrinsecamente suscetíveis ao fenômeno da alucinação na geração de linguagem natural, definido como a produção de conteúdo gramaticalmente coerente e persuasivo, porém sem sustentação nos fatos ou nas fontes consultadas. Os autores categorizam essas falhas em alucinações intrínsecas — quando o texto gerado contradiz diretamente a informação fornecida na entrada — e alucinações extrínsecas — quando o modelo introduz afirmações impossíveis de serem verificadas ou inventadas a partir de associações probabilísticas do pré-treinamento (JI et al., 2023).

Ampliando esse diagnóstico especificamente para a geração moderna de LLMs, Zhang et al. (2023) ressaltam que a alucinação manifesta-se na forma de anacronismos factuais, extrapolação indevida de regras metodológicas e fabricação de citações bibliográficas inexistentes, comprometendo a confiabilidade acadêmica de assistentes conversacionais não restritos. Além da tendência à fabricação em memória paramétrica, Shi et al. (2023) evidenciaram empiricamente que LLMs podem ser facilmente distraídos por informações irrelevantes presentes no contexto de entrada: a inserção de trechos sem relação estrita com a tarefa solicitada degrada de maneira acentuada a precisão do raciocínio do modelo. Essa dupla constatação — o risco de alucinação na ausência de fontes e o risco de degradação semântica pelo excesso de ruído contextual — impõe requisitos rigorosos de engenharia para o uso de IA generativa na educação científica.

## 2.2 Geração Aumentada por Recuperação (RAG) e Bancos Vetoriais

Para mitigar a dependência exclusiva da memória paramétrica e reduzir a incidência de alucinações extrínsecas em tarefas intensivas em conhecimento, Lewis et al. (2020) formalizaram a arquitetura de Geração Aumentada por Recuperação (*Retrieval-Augmented Generation* – RAG). A abordagem combina dois componentes complementares: uma memória paramétrica representada pelo modelo de linguagem pré-treinado e uma memória não paramétrica constituída por um repositório externo de documentos indexados na forma de representações vetoriais densas (*embeddings*). Diante de uma consulta do usuário, um mecanismo recuperador calcula a similaridade vetorial entre a pergunta e os fragmentos armazenados, injetando os trechos mais pertinentes diretamente no contexto do modelo gerador antes da síntese da resposta (LEWIS et al., 2020).

Em levantamento abrangente sobre a evolução desse paradigma, Gao et al. (2023) distinguem arquiteturas de RAG em três gerações — *Naive*, *Advanced* e *Modular RAG* — e enfatizam a relevância das decisões de pré-processamento e recuperação para a qualidade final das respostas. Aspectos como o tamanho e a sobreposição na fragmentação textual (*chunking*), a qualidade do modelo de *embeddings* e a calibração do número de trechos recuperados ($k$) determinam o equilíbrio entre cobertura conceitual e ruído semântico (GAO et al., 2023). Bancos vetoriais dedicados, como o ChromaDB, viabilizam essa busca por proximidade semântica em milissegundos, permitindo que o modelo responda de forma auditável e com rastreabilidade até as obras originais.

No contexto específico deste trabalho, a combinação entre os achados de Lewis et al. (2020), Gao et al. (2023) e Shi et al. (2023) fundamenta diretamente a decisão arquitetural híbrida adotada no sistema. Na etapa de consultoria e auditoria metodológica de rascunhos, a recuperação vetorial estrita ancorada em manuais de metodologia científica e operando com temperatura zero é indispensável para impedir invenções normativas e assegurar citações autênticas. Em contrapartida, durante os turnos iniciais de ideação temática, o desacoplamento temporário do RAG evita que fragmentos genéricos de manuais metodológicos atuem como contexto distrativo (SHI et al., 2023) sobre subáreas técnicas contemporâneas da Computação, preservando tanto a fluidez dialógica quanto a especificidade terminológica.

## 2.3 Questionamento Socrático e Mediação Pedagógica na Pesquisa Científica

Do ponto de vista pedagógico, a adoção de assistentes baseados em LLMs corre o risco de reforçar uma postura passiva do aprendiz quando o sistema limita-se a entregar respostas prontas, projetos fechados ou soluções imediatas. Como alternativa a esse padrão diretivo, o método socrático fundamenta-se na condução dialética por meio de perguntas sistemáticas, reflexivas e progressivas que levam o interlocutor a examinar pressupostos, explicitar lacunas de raciocínio e construir conclusões próprias (PAUL; ELDER, 2006). Segundo Paul e Elder (2006), o questionamento socrático disciplinado estimula o pensamento crítico ao exigir clareza conceitual, verificação de evidências, análise de implicações e consideração de perspectivas alternativas.

Essa mediação dialógica mostra-se particularmente estratégica diante das dificuldades observadas na formação científica de estudantes de cursos de Computação. Conforme destaca Wazlawick (2014), um dos equívocos mais frequentes em projetos de graduação e pós-graduação reside em confundir o desenvolvimento operacional de um artefato de software — entendido como atividade de engenharia ou programação — com a formulação de uma investigação científica dotada de problema bem delimitado, contribuição de conhecimento, hipótese falseável e método rigoroso de validação empírica. Da mesma forma, Berndtsson et al. (2008) apontam que alunos na transição para o Trabalho de Conclusão de Curso (TCC) enfrentam grande dificuldade para distinguir objetivos práticos de questões investigativas testáveis e para selecionar procedimentos metodológicos coerentes com o tempo disponível.

Somando-se ao desafio epistemológico, Dugan Jr. e Polanski (2006) observam que currículos de Computação historicamente priorizam competências de codificação e resolução técnica de problemas, deixando o desenvolvimento da escrita e da estruturação científica para as etapas finais da graduação. Por conseguinte, a introdução de um orquestrador socrático que conduz o estudante em rodadas de afunilamento progressivo — oferecendo alternativas metodológicas balanceadas sem suprimir a autonomia de resposta dissertativa — atua como suporte cognitivo (*scaffolding*) para transformar interesses difusos em propostas investigativas exequíveis e metodologicamente consistentes. Além disso, como o núcleo dialógico de ideação e geração documental apoia-se em diretrizes estruturais de formulação científica, seu funcionamento revela-se extensível também a estudantes de outras áreas do conhecimento.

## 2.4 Design Science Research (DSR) e Modelo de Aceitação Tecnológica (TAM)

Em função da natureza aplicada deste trabalho, que envolve a concepção de um sistema computacional voltado à resolução de um problema real de orientação acadêmica, adota-se o paradigma metodológico da *Design Science Research* (DSR). Diferentemente de pesquisas puramente descritivas ou explicativas das ciências naturais e sociais, a DSR orienta-se pela construção e avaliação rigorosa de artefatos inovadores — construtos, modelos, métodos ou instanciações funcionais — concebidos para solucionar problemas relevantes identificados em um domínio organizacional ou educacional (HEVNER et al., 2004). Hevner et al. (2004) estabelecem que o rigor da DSR reside no ciclo contínuo entre relevância prática no ambiente de aplicação, fundamentação na base de conhecimento científico existente e ciclos iterativos de construção e avaliação do artefato.

Complementando essa visão, Vaishnavi e Kuechler (2015) descrevem o processo da DSR em cinco fases encadeadas e retroalimentadas: conscientização do problema, sugestão de alternativas de projeto, desenvolvimento da instanciação, avaliação empírica e conclusão com comunicação das contribuições. Essa perspectiva iterativa reflete fielmente o percurso de engenharia do agente proposto nesta monografia, no qual sessões preliminares de teste e a própria auditoria automatizada do artefato revelaram oportunidades de ajuste na calibragem de *prompts*, no processamento tipográfico de PDFs e na separação explícita entre hipótese, método e cronograma.

Para mensurar empiricamente a recepção do artefato junto aos estudantes na etapa de avaliação, utiliza-se o Modelo de Aceitação Tecnológica (*Technology Acceptance Model* – TAM), formulado por Davis (1989). O TAM postula que a intenção de uso e a adoção efetiva de um sistema computacional são determinadas principalmente por duas crenças perceptivas mensuradas por escalas psicométricas padronizadas: a **Utilidade Percebida** (*Perceived Usefulness* – PU), definida como o grau em que o usuário acredita que a ferramenta aprimora seu desempenho na tarefa, e a **Facilidade de Uso Percebida** (*Perceived Ease of Use* – PEOU), entendida como o grau em que o usuário percebe que a interação com o sistema ocorre livre de esforço cognitivo ou operacional excessivo (DAVIS, 1989). A associação entre DSR, avaliação comparativa de maturidade metodológica e questionário TAM permite aferir tanto a eficácia técnica do artefato quanto sua viabilidade de adoção no ambiente universitário.

## 2.5 Trabalhos Relacionados

A interseção entre LLMs, arquitetura RAG, tutoria socrática e apoio ao ensino superior tem concentrado um volume expressivo de pesquisas recentes. Para situar a originalidade e o posicionamento arquitetural deste trabalho, selecionaram-se sete contribuições relevantes publicadas entre 2024 e 2026, agrupadas em três eixos temáticos complementares.

### 2.5.1 Tutores Inteligentes e Mediação Pedagógica em Computação

No contexto do ensino introdutório de Computação em larga escala, Liu et al. (2024) apresentaram a incorporação de inteligência artificial generativa na disciplina CS50 da Universidade de Harvard por meio do sistema CS50.ai. Em vez de permitir o uso irrestrito de *chatbots* comerciais que entregam código pronto, os autores implementaram diretrizes pedagógicas que orientam o agente a atuar como um tutor virtual de apoio conceitual e depuração guiada, preservando a integridade acadêmica e o protagonismo do estudante (LIU et al., 2024). Embora demonstre alta eficácia na mediação educacional em Computação, a solução concentra-se em conteúdos de programação introdutória, não contemplando o planejamento de pesquisa científica ou a consulta a literatura metodológica.

De maneira convergente, Kazemitabaar et al. (2024) desenvolveram e avaliaram o sistema **CodeAid**, um assistente baseado em LLM implantado durante 12 semanas em uma disciplina com 700 estudantes de programação. A ferramenta substitui a entrega direta de respostas por explicações conceituais, pseudocódigo comentado linha a linha e sugestões localizadas sobre trechos submetidos pelos alunos, resultando em quatro diretrizes de projeto voltadas ao equilíbrio entre facilidade de uso e engajamento cognitivo (KAZEMITABAAR et al., 2024). Assim como o CS50.ai, o CodeAid evidencia o valor de restringir respostas diretas para estimular a reflexão discente, mas restringe-se ao apoio à codificação, sem suporte à formulação de hipóteses ou estruturação de TCCs.

Com foco explícito na técnica dialética, Favero et al. (2024) propuseram um *chatbot* educacional estritamente socrático destinado a fomentar o pensamento crítico e a autorreflexão sem fornecer respostas diretas aos alunos. Utilizando modelos de código aberto de menor porte (família Llama 2 de 7B e 13B parâmetros) com ajuste de instruções para viabilizar execução local e privacidade de dados, os autores comprovaram em experimentos controlados que o diálogo socrático promove maior raciocínio reflexivo em comparação a *chatbots* convencionais (FAVERO et al., 2024). Entretanto, o sistema não emprega pipeline RAG conectado a obras de referência nem sintetiza artefatos documentais estruturados de pesquisa.

### 2.5.2 Chatbots Educacionais Baseados em RAG

Na vertente de sistemas educacionais ancorados em recuperação documental, Macas Moreno (2026) desenvolveu um protótipo de *chatbot* baseado em arquitetura RAG para apoiar estudantes universitários de Computação na adoção de práticas ágeis, como Scrum e Kanban. Em termos tecnológicos, o trabalho apresenta proximidade arquitetural relevante com a presente proposta ao integrar *frameworks* modernos como LangChain e o banco vetorial ChromaDB, indexando guias oficiais de referência para mitigar alucinações e fundamentar bibliograficamente as respostas (MACAS MORENO, 2026). Contudo, a solução atua primordialmente como assistente de consulta reativa sobre metodologias ágeis de desenvolvimento, sem incorporar orquestração socrática para afunilamento de ideias nem geração de planos de investigação científica.

Em cenário nacional recente, Ribeiro Neto et al. (2026) apresentaram no Simpósio Brasileiro de Engenharia de Software (SBES) um *chatbot* educacional voltado ao ensino de *MLOps* (*Machine Learning Operations*), combinando arquitetura RAG para precisão técnica sobre base de conhecimento validada com mecânicas de gamificação para aumentar o engajamento discente. Os autores avaliaram a precisão e a relevância das respostas utilizando a estratégia automatizada de *LLM-as-a-Judge* associada à coleta de percepções dos usuários (RIBEIRO NETO et al., 2026). Embora confirme a efetividade do RAG em temas complexos da Computação no contexto brasileiro, o enfoque do estudo recai sobre assimilação gamificada de conteúdos técnicos, diferenciando-se da mediação reflexiva de metodologia científica e da auditoria de anteprojetos.

### 2.5.3 Inteligência Artificial na Ideação e Formulação Científica

Voltando-se diretamente para a etapa criativa da pesquisa acadêmica, Si, Yang e Hashimoto (2024) conduziram um estudo empírico em larga escala envolvendo mais de 100 pesquisadores de Processamento de Linguagem Natural para comparar ideias científicas geradas por agentes baseados em LLM (apoiados por recuperação de artigos) contra propostas elaboradas por especialistas humanos. Os resultados mostraram que ideias geradas por IA foram avaliadas como estatisticamente mais originais ($p < 0,05$), porém apresentaram menor viabilidade técnica de execução do que aquelas concebidas por humanos, além de limitações na autoavaliação autônoma pelo próprio modelo (SI; YANG; HASHIMOTO, 2024). Essa evidência empírica reforça a premissa central desta pesquisa: a geração autônoma de temas por IA não deve substituir o julgamento do pesquisador, exigindo mediação humana iterativa, comparação entre rotas alternativas e análise explícita de riscos e contingências.

Aproximando-se ainda mais da confluência entre diálogo reflexivo e recuperação documental para pesquisa acadêmica, Lefton et al. (2025) propuseram uma abordagem de **RAG Socrático** (*Socratic RAG*) voltada a conectar consultas iniciais formuladas por usuários em linguagem natural a Sistemas de Organização do Conhecimento (*Knowledge Organization Systems* – KOS), como a taxonomia *ACM Computing Classification System*. Por meio de perguntas dialógicas iterativas combinadas à recuperação semântica, o agente auxilia estudantes e pesquisadores a traduzir interesses vagos em descritores formais da literatura (LEFTON et al., 2025). Embora compartilhe a motivação de reduzir o atrito inicial da delimitação temática via RAG e método socrático, a abordagem de Lefton et al. (2025) concentra-se no mapeamento taxonômico de descritores, não abrangendo a síntese comparativa de hipóteses, protocolos e cronogramas em PDF nem a auditoria textual de anteprojetos submetidos pelos alunos.

### 2.5.4 Análise Comparativa e Posicionamento deste Trabalho

O Quadro 2.1 sintetiza as principais características dos sete trabalhos analisados frente ao artefato desenvolvido nesta pesquisa.

**Quadro 2.1 – Comparativo entre Trabalhos Relacionados e o Artefato Proposto**

| Trabalho | Domínio de Aplicação | RAG Documental | Mediação Socrática | Geração de Plano Estratégico (PDF) | Auditoria de Rascunhos |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Liu et al. (2024) – *CS50.ai* | Programação introdutória | Parcial (material do curso) | Sim (guardrails pedagógicos) | Não | Parcial (código) |
| Kazemitabaar et al. (2024) – *CodeAid* | Programação introdutória | Não | Parcial (dicas e pseudocódigo) | Não | Parcial (código) |
| Favero et al. (2024) | Pensamento crítico educacional | Não | Sim | Não | Não |
| Macas Moreno (2026) | Metodologias ágeis (Computação) | Sim (ChromaDB) | Não | Não | Não |
| Ribeiro Neto et al. (2026) | Ensino de MLOps (Computação) | Sim (com gamificação) | Não | Não | Não |
| Si, Yang e Hashimoto (2024) | Ideação científica em PLN | Sim (artigos) | Não | Parcial (ideia textual) | Não |
| Lefton et al. (2025) – *Socratic RAG* | Mapeamento taxonômico de pesquisa | Sim (KOS / ACM CCS) | Sim | Não | Não |
| **Este Trabalho (2026)** | **Metodologia científica e TCC (Computação e afins)** | **Sim (21 obras, ChromaDB)** | **Sim (4 alternativas + texto livre)** | **Sim (Caminhos A/B, Hipótese, Riscos e Cronograma)** | **Sim (RAG estrito $T=0,0$ em PDF/TXT)** |

Fonte: Elaborado pelo autor (2026).

A análise comparativa evidencia uma lacuna clara na literatura: os tutores socráticos consolidados em Computação concentram-se majoritariamente no ensino de programação (LIU et al., 2024; KAZEMITABAAR et al., 2024), ao passo que os sistemas baseados em RAG no ensino de Engenharia de Software e áreas correlatas operam de modo predominantemente reativo ou instrucional sobre conteúdos específicos (MACAS MORENO, 2026; RIBEIRO NETO et al., 2026). Mesmo propostas direcionadas à pesquisa científica tendem a atuar ou na geração autônoma com desafios de exequibilidade (SI; YANG; HASHIMOTO, 2024) ou na categorização taxonômica inicial (LEFTON et al., 2025).

Este trabalho distingue-se ao integrar, em uma arquitetura web aberta e auditável em Python, três capacidades raramente reunidas em um único artefato: (i) um orquestrador socrático desacoplado de buscas prematuras para conduzir o afunilamento temático sem ruído contextual; (ii) a síntese automatizada e exportável em PDF de um Documento Estratégico contendo pergunta norteadora, dois caminhos comparativos dotados de hipótese testável, *baseline*, delineamento metodológico separado do cronograma e análise de riscos; e (iii) um consultor metodológico estrito ($T=0,0$) ancorado em 21 obras de referência, apto tanto a responder dúvidas quanto a auditar rascunhos completos submetidos pelos discentes.

## 2.6 Síntese do Capítulo

Neste capítulo, foram consolidados os fundamentos conceituais que norteiam a concepção tecnológica e pedagógica do sistema — abrangendo capacidades e alucinações de LLMs, arquiteturas RAG, questionamento socrático, metodologia científica em Computação, *Design Science Research* e o Modelo de Aceitação Tecnológica (TAM) —, bem como o panorama dos trabalhos correlatos entre 2024 e 2026. Com base nesse referencial teórico e nas lacunas identificadas no Quadro 2.1, o capítulo seguinte detalha o enquadramento metodológico da pesquisa, o delineamento experimental adotado com estudantes e os instrumentos empregados para avaliar a eficácia e a aceitação do artefato.

## Referências Bibliográficas Citadas neste Capítulo

BERNDTSSON, Mikael et al. **Thesis Projects**: A Guide for Students in Computer Science and Information Systems. 2. ed. London: Springer, 2008.

BROWN, Tom B. et al. Language Models are Few-Shot Learners. In: **Advances in Neural Information Processing Systems (NeurIPS 2020)**. [S.l.: s.n.], v. 33, p. 1877-1901, 2020.

DAVIS, Fred D. Perceived Usefulness, Perceived Ease of Use, and User Acceptance of Information Technology. **MIS Quarterly**, v. 13, n. 3, p. 319-340, 1989.

DUGAN JR., Robert F.; POLANSKI, Virginia G. Writing for Computer Science: A Taxonomy of Writing Tasks and General Advice. **Journal of Computing Sciences in Colleges**, v. 21, n. 6, p. 191-203, 2006.

FAVERO, Lucile et al. Enhancing Critical Thinking in Education by means of a Socratic Chatbot. In: **ECAI 2024 International Workshop on AI in Education and Educational Research (AIEER)**. Santiago de Compostela: arXiv preprint arXiv:2409.05511, 2024.

GAO, Yunfan et al. Retrieval-Augmented Generation for Large Language Models: A Survey. **arXiv preprint arXiv:2312.10997**, 2023.

HEVNER, Alan R. et al. Design Science in Information Systems Research. **MIS Quarterly**, v. 28, n. 1, p. 75-105, 2004.

JI, Ziwei et al. Survey of Hallucination in Natural Language Generation. **ACM Computing Surveys**, v. 55, n. 12, p. 1-38, 2023.

KAZEMITABAAR, Majeed et al. CodeAid: Evaluating a Classroom Deployment of an LLM-based Programming Assistant that Balances Student and Educator Needs. In: **Proceedings of the 2024 CHI Conference on Human Factors in Computing Systems (CHI 2024)**. New York: ACM, 2024. DOI: 10.1145/3613904.3642773.

LEFTON, Lew et al. A Socratic RAG Approach to Connect Natural Language Queries on Research Topics with Knowledge Organization Systems. **arXiv preprint arXiv:2502.15005**, 2025.

LEWIS, Patrick et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. In: **Advances in Neural Information Processing Systems (NeurIPS 2020)**. [S.l.: s.n.], v. 33, p. 9459-9474, 2020.

LIU, Rongxin et al. Teaching CS50 with AI: Leveraging Generative Artificial Intelligence in Computer Science Education. In: **Proceedings of the 55th ACM Technical Symposium on Computer Science Education (SIGCSE 2024)**. New York: ACM, v. 1, p. 750-756, 2024. DOI: 10.1145/3626252.3630938.

MACAS MORENO, Andy Joel. **Desarrollo de un prototipo de Chatbot Educativo para apoyo en la adopción de prácticas ágiles en estudiantes universitarios de Computación**. 2026. Trabalho de Conclusão de Curso (Engenharia em Ciência da Computação) – Universidad Politécnica Salesiana, Equador, 2026.

PAUL, Richard; ELDER, Linda. **The Thinker's Guide to the Art of Socratic Questioning**. Dillon Beach: Foundation for Critical Thinking, 2006.

RIBEIRO NETO, Luiz Gomes et al. RAG e Gamificação no Ensino de MLOps: Avaliação da Precisão e Relevância de um Chatbot Educacional por "LLM as Judge". In: **XL Simpósio Brasileiro de Engenharia de Software (SBES 2026)**. Porto Alegre: Sociedade Brasileira de Computação (SBC), p. 1498-1501, 2026. DOI: 10.5753/sbes.2026.28943.

SHI, Freda et al. Large Language Models Can Be Easily Distracted by Irrelevant Context. In: **Proceedings of the 40th International Conference on Machine Learning (ICML 2023)**. PMLR, v. 202, p. 31210-31227, 2023.

SI, Chenglei; YANG, Diyi; HASHIMOTO, Tatsunori. Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers. **arXiv preprint arXiv:2409.04109**, 2024.

VAISHNAVI, Vijay K.; KUECHLER, William. **Design Science Research Methods and Patterns**: Innovating Information and Communication Technology. 2. ed. Boca Raton: CRC Press, 2015.

VASWANI, Ashish et al. Attention Is All You Need. In: **Advances in Neural Information Processing Systems (NeurIPS 2017)**. [S.l.: s.n.], v. 30, p. 5998-6008, 2017.

WAZLAWICK, Raul Sidnei. **Metodologia de Pesquisa para Ciência da Computação**. 2. ed. Rio de Janeiro: Elsevier / Campus, 2014.

ZHANG, Yue et al. Siren's Song in the AI Ocean: A Survey on Hallucination in Large Language Models. **arXiv preprint arXiv:2309.01219**, 2023.
