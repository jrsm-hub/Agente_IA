# 2 FUNDAMENTAÇÃO TEÓRICA E TRABALHOS RELACIONADOS

Este capítulo reúne os fundamentos conceituais que sustentam a arquitetura e a avaliação do agente — LLMs e alucinações, RAG e bancos vetoriais, questionamento socrático, DSR e TAM — e posiciona o artefato frente a oito trabalhos relacionados publicados entre 2024 e 2026.

## 2.1 Modelos de Linguagem de Grande Escala e Alucinações

Os Modelos de Linguagem de Grande Escala (*Large Language Models* – LLMs), estruturados sobre a arquitetura *Transformer* (VASWANI et al., 2017), operam por previsão probabilística de *tokens*, exibindo capacidade generalista de seguir instruções em linguagem natural em tarefas com poucos exemplos (BROWN et al., 2020). Essa flexibilidade permite construir interfaces conversacionais capazes de conduzir entrevistas iterativas e gerar documentos técnicos estruturados.

Contudo, por dependerem de distribuições estatísticas em vez de verificação factual explícita, LLMs estão sujeitos a **alucinações** — geração de afirmações, métodos ou referências bibliográficas plausíveis na forma, mas incorretos ou inexistentes (JI et al., 2023; ZHANG et al., 2023). Além disso, Shi et al. (2023) demonstraram que o desempenho de LLMs degrada significativamente diante de contexto irrelevante (*distraction*), evidenciando a importância de fornecer informações externas apenas nos momentos em que agregam rigor real à tarefa.

## 2.2 Geração Aumentada por Recuperação (RAG) e Bancos Vetoriais

A arquitetura *Retrieval-Augmented Generation* (RAG), proposta por Lewis et al. (2020), mitiga limitações da memória paramétrica ao combinar busca externa em uma base documental curada com a capacidade generativa do LLM. Conforme sintetizado por Gao et al. (2023), o fluxo típico compreende duas fases:

1. **Indexação:** extração textual de documentos de referência, segmentação em fragmentos (*chunks*) com sobreposição controlada e conversão em vetores densos (*embeddings*) armazenados em um banco vetorial;
2. **Recuperação e geração:** conversão da consulta do usuário em vetor, busca pelos *k* fragmentos semanticamente mais próximos (ex.: similaridade de cosseno) e inclusão desses trechos no *prompt* para ancorar a resposta.

Na educação científica, o RAG permite fundamentar orientações metodológicas em livros e manuais reconhecidos, elevando a rastreabilidade das respostas (RIBEIRO NETO et al., 2026).

## 2.3 Questionamento Socrático e Mediação na Pesquisa Científica

O questionamento socrático, sistematizado por Paul e Elder (2006), emprega perguntas graduais voltadas a esclarecer conceitos, investigar pressupostos e avaliar implicações, evitando a entrega passiva de respostas prontas. No ensino superior de Computação, essa postura atua como andaime cognitivo (*scaffolding*) frente a duas dificuldades clássicas: confundir a implementação de um sistema com pesquisa científica (WAZLAWICK, 2014) e avançar para o TCC sem domínio consolidado da escrita e do método (BERNDTSSON et al., 2008; DUGAN JR.; POLANSKI, 2006).

Quando combinado a alternativas estruturadas e resposta livre, o afunilamento socrático reduz o custo cognitivo da página em branco ao mesmo tempo em que preserva a decisão do estudante sobre o recorte do projeto.

## 2.4 Design Science Research (DSR) e Modelo de Aceitação Tecnológica (TAM)

A *Design Science Research* (DSR) orienta investigações em Computação e Sistemas de Informação focadas na construção e avaliação iterativa de artefatos úteis para problemas reais (HEVNER et al., 2004). Operacionalmente, o modelo processual de Vaishnavi e Kuechler (2015) articula ciclos sucessivos de conscientização do problema, sugestão, desenvolvimento, avaliação e conclusão, nos quais evidências empíricas retroalimentam o refinamento do software.

Para avaliar a percepção dos estudantes sobre o artefato, adota-se o Modelo de Aceitação Tecnológica (*Technology Acceptance Model* – TAM), formulado por Davis (1989). O modelo concentra-se em duas crenças centrais: **Utilidade Percebida** (*Perceived Usefulness* – PU), grau em que o usuário acredita que o sistema melhora seu desempenho na tarefa, e **Facilidade de Uso Percebida** (*Perceived Ease of Use* – PEOU), grau em que percebe a interação livre de esforço excessivo.

Conforme a revisão consolidada de Marangunić e Granić (2015), enquanto estudos em larga escala utilizam modelagem de equações estruturais e regressões para testar relações causais entre construtos do TAM, investigações voltadas a contextos específicos se beneficiam de métodos qualitativos e mistos. Nessa direção, em estudo-piloto recente na área de Engenharia de Software com tutor educacional de IA pedagogicamente restrito (*RockStartIT Tutor*), Happe et al. (2026) avaliaram a aceitação sob o TAM com amostra reduzida (`n = 13`, entre estudantes e docentes), apoiando-se em achados descritivos de utilidade percebida e *feedback* qualitativo sem modelagem estrutural — recorte que fundamenta diretamente a estratégia adotada neste trabalho.

## 2.5 Trabalhos Relacionados

Para posicionar com precisão a proposta deste TCC, analisaram-se **oito trabalhos recentes (`2024–2026`)**, organizados em três eixos: tutores pedagógicos em Computação, *chatbots* educacionais com RAG e sistemas de apoio à ideação e formulação científica.

### 2.5.1 Tutores Socráticos e Mediação Pedagógica

No ensino introdutório de Computação, Liu, R. et al. (2024) implantaram o **CS50.ai** na disciplina CS50 de Harvard, aplicando restrições pedagógicas para que o LLM atuasse como tutor conceitual em vez de entregar código pronto. Embora demonstre sucesso em escala na mediação educacional, o sistema concentra-se em programação introdutória e não aborda o planejamento de pesquisa científica.

Com foco explícito na técnica dialética, Favero et al. (2024) desenvolveram um *chatbot* estritamente socrático baseado em modelos *open-weights* locais (Llama 2) para estimular pensamento crítico sem fornecer respostas diretas. O estudo confirma o ganho reflexivo da abordagem socrática, porém não integra RAG sobre manuais de referência nem sintetiza planos documentais estruturados.

### 2.5.2 Chatbots Educacionais com RAG

No cenário brasileiro, Ribeiro Neto et al. (2026) apresentaram no Simpósio Brasileiro de Engenharia de Software (SBES) um *chatbot* para ensino de *MLOps* combinando RAG sobre base validada e gamificação, avaliado por *LLM-as-a-Judge*. O trabalho comprova a viabilidade do RAG em conteúdos técnicos complexos da Computação, mas atua em formato instrucional/gamificado, sem mediação socrática para ideação científica nem geração de anteprojetos em PDF.

### 2.5.3 Inteligência Artificial na Ideação e Formulação Científica

Em estudo em larga escala com mais de 100 pesquisadores de PLN, Si, Yang e Hashimoto (2024) compararam ideias geradas autonomamente por agentes com LLM e recuperação de artigos contra propostas humanas. As ideias da IA mostraram maior originalidade percebida, mas **menor viabilidade técnica de execução**, reforçando a necessidade de interação humana iterativa e análise explícita de riscos.

Na mesma linha de automação, Baek et al. (2024) propuseram o **ResearchAgent**, que gera e refina ideias, métodos e desenhos experimentais a partir de grafos acadêmicos e múltiplos agentes revisores. Embora avançado na geração textual, adota condução totalmente automatizada, sem *scaffolding* pedagógico para graduandos iniciantes.

Aproximando-se da cocriação interativa, Liu, Y. et al. (2024) desenvolveram o **CoQuest** (CHI 2024, avaliado com `n = 20` pesquisadores de IHC), uma interface em três painéis com grafos de artigos para cocriar perguntas de pesquisa em largura ou profundidade. Já Pu et al. (2025) apresentaram o **IdeaSynth** (CHI 2025, `n = 20` em laboratório e `n = 7` em estudo de campo), um *canvas* em nós (*facets*: problema, solução, avaliação e contribuição) apoiado em literatura científica. Apesar de robustos, ambos pressupõem **familiaridade prévia com pesquisa e manipulação de interfaces complexas**, atendendo pesquisadores experientes — e não estudantes travados na página em branco — e sem impor separação formal entre método científico e cronograma em um documento consolidado.

Por fim, Lefton et al. (2025) propuseram o **Socratic RAG**, combinando diálogo socrático e busca semântica para traduzir consultas livres em descritores de taxonomias científicas (como ACM CCS). Entretanto, o sistema acopla a busca vetorial desde os turnos iniciais e encerra no mapeamento taxonômico, sem gerar propostas metodológicas estruturadas.

### 2.5.4 Análise Comparativa e Diferenciais deste Trabalho

O Quadro 2.1 contrasta os oito trabalhos analisados frente ao artefato proposto segundo dimensões alinhadas ao escopo real avaliado.

**Quadro 2.1 – Comparativo entre Trabalhos Relacionados e o Artefato Proposto**

| Trabalho | Público-Alvo | Mediação Socrática | Desacoplamento Ideação vs. RAG | Entrega Estruturada de Projeto (PDF) | Triangulação com Telemetria Real |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Liu, R. et al. (2024) – *CS50.ai* | Graduandos (programação) | Sim | Não | Não | Parcial |
| Favero et al. (2024) | Estudantes (pensamento crítico) | Sim | Não (sem RAG) | Não | Não |
| Ribeiro Neto et al. (2026) | Graduandos (MLOps) | Não (reativo) | Não | Não | Não |
| Si, Yang e Hashimoto (2024) | Pesquisadores (PLN) | Não (autônomo) | Não | Parcial (ideia textual) | Não |
| Baek et al. (2024) – *ResearchAgent* | Pesquisadores (avançado) | Não (autônomo) | Não | Parcial (rascunho) | Não |
| Liu, Y. et al. (2024) – *CoQuest* | Pesquisadores (IHC) | Parcial (exploração) | Não | Não (só pergunta) | Parcial (*logs* UI) |
| Pu et al. (2025) – *IdeaSynth* | Pesquisadores (*canvas*) | Não (nós manuais) | Não | Parcial (nós/texto) | Sim (`n = 7` campo) |
| Lefton et al. (2025) – *Socratic RAG* | Pesquisadores (taxonomia) | Sim | Não (acoplado) | Não (só descritores) | Não |
| **Este Trabalho (2026)** | **Graduandos iniciantes (Computação e afins)** | **Sim (4 opções clicáveis + texto livre)** | **Sim (`COLETA` sem RAG + `DIALOGO_ABERTO` com RAG em 21 obras)** | **Sim (PDF: Caminhos A/B, Hipótese + *Baseline*, Riscos e Cronograma)** | **Sim (Forms + Firestore + auditoria `E1–E5`)** |

Fonte: Elaborado pelo autor (2026).

Nota-se, além da lacuna funcional, que mesmo publicações de referência em IHC (como *CoQuest*, `n = 20`, e *IdeaSynth*, `n = 7` em campo) conduzem avaliações exploratórias e qualitativas com amostras reduzidas para validar o potencial inicial de artefatos interativos.

Este trabalho distingue-se por **quatro diferenciais verificáveis** (conectados diretamente às evidências do Capítulo 5):

1. **Baixo atrito cognitivo para iniciantes** (vs. *CoQuest*, *IdeaSynth* e *ResearchAgent*): substituição de *canvas* complexos ou *prompts* livres por rodadas guiadas com quatro botões clicáveis e campo opcional;
2. **Desacoplamento arquitetural entre ideação e RAG** (vs. *Socratic RAG* acoplado e Favero et al. (2024) sem base bibliográfica): coleta socrática rápida sem ruído vetorial, acionando RAG em `21` obras apenas após a consolidação da proposta;
3. **Entrega acionável pronta para orientação** (vs. *CoQuest*, focado na pergunta, e Si, Yang e Hashimoto (2024), com baixa viabilidade): geração automática em PDF de dois caminhos comparativos dotados de hipótese com *baseline*, riscos e cronograma separado do método;
4. **Avaliação transparente por triangulação comportamental** (vs. estudos apenas de autorrelato): cruzamento entre questionário TAM, auditoria documental `E1–E5` e *logs* do Firestore, expondo inclusive limitações reais de uso.

## Referências Bibliográficas Citadas neste Capítulo

BAEK, Jinheon et al. **ResearchAgent**: Iterative Research Idea Generation over Scientific Literature with Large Language Models. arXiv preprint arXiv:2404.07738, 2024. DOI: 10.48550/arXiv.2404.07738.

BERNDTSSON, Mikael et al. **Thesis Projects**: A Guide for Students in Computer Science and Information Systems. 2. ed. London: Springer, 2008.

BROWN, Tom B. et al. Language Models are Few-Shot Learners. In: **Advances in Neural Information Processing Systems (NeurIPS 2020)**. [S. l.: s. n.], v. 33, p. 1877-1901, 2020.

DAVIS, Fred D. Perceived Usefulness, Perceived Ease of Use, and User Acceptance of Information Technology. **MIS Quarterly**, v. 13, n. 3, p. 319-340, 1989.

DUGAN JR., Robert F.; POLANSKI, Virginia G. Writing for Computer Science: A Taxonomy of Writing Tasks and General Advice. **Journal of Computing Sciences in Colleges**, v. 21, n. 6, p. 191-203, 2006.

FAVERO, Lucile et al. Enhancing Critical Thinking in Education by means of a Socratic Chatbot. In: **Proceedings of the ECAI 2024 International Workshop on AI in Education and Educational Research (AIEER)**. Santiago de Compostela, 2024. DOI: 10.48550/arXiv.2409.05511.

GAO, Yunfan et al. **Retrieval-Augmented Generation for Large Language Models**: A Survey. arXiv preprint arXiv:2312.10997, 2023. DOI: 10.48550/arXiv.2312.10997.

GIL, Antonio Carlos. **Como Elaborar Projetos de Pesquisa**. 6. ed. São Paulo: Atlas, 2017.

HAPPE, Lucia et al. An Experience Report on a Pedagogically Controlled, Curriculum-Constrained AI Tutor for SE Education. In: **Proceedings of the IEEE/ACM 48th International Conference on Software Engineering: Companion Proceedings (ICSE-Companion — SEET)**. New York: ACM, p. 312-322, 2026. DOI: 10.1145/3786580.3786947.

HEVNER, Alan R. et al. Design Science in Information Systems Research. **MIS Quarterly**, v. 28, n. 1, p. 75-105, 2004.

JI, Ziwei et al. Survey of Hallucination in Natural Language Generation. **ACM Computing Surveys**, v. 55, n. 12, p. 1-38, 2023.

LEFTON, Lew et al. **A Socratic RAG Approach to Connect Natural Language Queries on Research Topics with Knowledge Organization Systems**. arXiv preprint arXiv:2502.15005, 2025. DOI: 10.48550/arXiv.2502.15005.

LEWIS, Patrick et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. In: **Advances in Neural Information Processing Systems (NeurIPS 2020)**. [S. l.: s. n.], v. 33, p. 9459-9474, 2020.

LIU, Rongxin et al. Teaching CS50 with AI: Leveraging Generative Artificial Intelligence in Computer Science Education. In: **Proceedings of the 55th ACM Technical Symposium on Computer Science Education (SIGCSE 2024)**. New York: ACM, v. 1, p. 750-756, 2024. DOI: 10.1145/3626252.3630938.

LIU, Yiren et al. CoQuest: Exploring Research Question Co-Creation with an LLM-based Agent. In: **Proceedings of the 2024 CHI Conference on Human Factors in Computing Systems (CHI 2024)**. New York: ACM, 2024. DOI: 10.1145/3613904.3642698.

MARANGUNIĆ, Nikola; GRANIĆ, Andrina. Technology acceptance model: a literature review from 1986 to 2013. **Universal Access in the Information Society**, v. 14, p. 81-95, 2015. DOI: 10.1007/s10209-014-0348-1.

PAUL, Richard; ELDER, Linda. **The Thinker's Guide to the Art of Socratic Questioning**. Dillon Beach: Foundation for Critical Thinking, 2006.

PU, Kevin et al. IdeaSynth: Iterative Research Idea Development Through Evolving and Composing Idea Facets with Literature-Grounded Feedback. In: **Proceedings of the 2025 CHI Conference on Human Factors in Computing Systems (CHI 2025)**. New York: ACM, 2025. DOI: 10.1145/3706598.3714057.

RIBEIRO NETO, Luiz Gomes et al. RAG e Gamificação no Ensino de MLOps: Avaliação da Precisão e Relevância de um Chatbot Educacional por "LLM as Judge". In: **XL Simpósio Brasileiro de Engenharia de Software (SBES 2026)**. Porto Alegre: SBC, p. 1498-1501, 2026. DOI: 10.5753/sbes.2026.28943.

SHI, Freda et al. Large Language Models Can Be Easily Distracted by Irrelevant Context. In: **Proceedings of the 40th International Conference on Machine Learning (ICML 2023)**. PMLR, v. 202, p. 31210-31227, 2023.

SI, Chenglei; YANG, Diyi; HASHIMOTO, Tatsunori. **Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers**. arXiv preprint arXiv:2409.04109, 2024. DOI: 10.48550/arXiv.2409.04109.

VAISHNAVI, Vijay K.; KUECHLER, William. **Design Science Research Methods and Patterns**: Innovating Information and Communication Technology. 2. ed. Boca Raton: CRC Press, 2015.

VASWANI, Ashish et al. Attention Is All You Need. In: **Advances in Neural Information Processing Systems (NeurIPS 2017)**. [S. l.: s. n.], v. 30, p. 5998-6008, 2017.

WAZLAWICK, Raul Sidnei. **Metodologia de Pesquisa para Ciência da Computação**. 2. ed. Rio de Janeiro: Elsevier / Campus, 2014.

ZHANG, Yue et al. **Siren's Song in the AI Ocean**: A Survey on Hallucination in Large Language Models. arXiv preprint arXiv:2309.01219, 2023. DOI: 10.48550/arXiv.2309.01219.
