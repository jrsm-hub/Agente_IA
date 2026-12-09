# 3 METODOLOGIA DA PESQUISA

Este capítulo descreve o enquadramento metodológico adotado para conceber, refinar e avaliar o agente inteligente híbrido proposto neste trabalho. Inicialmente, caracteriza-se a pesquisa quanto à sua natureza, abordagem e adoção da *Design Science Research* (DSR), detalhando os três ciclos iterativos de construção e aprimoramento do artefato. Em seguida, apresentam-se o delineamento experimental intrassujeito, o perfil dos participantes, as variáveis de perfil controladas e os instrumentos aplicados antes, durante e após a interação com o sistema. Por fim, explicam-se os critérios estruturados de avaliação da maturidade metodológica, os procedimentos de análise dos dados e as ameaças à validade consideradas no estudo.

## 3.1 Enquadramento Metodológico e *Design Science Research* (DSR)

Sob a perspectiva da metodologia científica aplicada à Computação, esta investigação caracteriza-se como uma pesquisa aplicada, de caráter tecnológico e abordagem mista (quantitativa e qualitativa), combinando a engenharia de um artefato computacional funcional com a avaliação empírica de sua eficácia e aceitação junto a estudantes (WAZLAWICK, 2014; GIL, 2017; PRODANOV; FREITAS, 2013). Conforme distinguem Lakatos e Marconi (2017), a articulação entre coleta estruturada de medidas numéricas e interpretação qualitativa de registros discursivos permite não apenas aferir magnitudes de efeito, mas também compreender os mecanismos cognitivos e operacionais subjacentes ao uso da ferramenta.

Para estruturar o percurso entre a identificação do problema educacional e a validação da solução tecnológica, adotou-se o paradigma da *Design Science Research* (DSR) (HEVNER et al., 2004). Na concepção de Hevner et al. (2004), a DSR organiza-se em torno de ciclos interdependentes de relevância (demandas reais do ambiente acadêmico), rigor (fundamentação na literatura científica e avaliação sistemática) e projeto (construção e refinamento iterativo do artefato). Operacionalmente, seguiu-se o modelo processual de cinco etapas de Vaishnavi e Kuechler (2015) — conscientização do problema, sugestão, desenvolvimento, avaliação e conclusão — materializado ao longo de três ciclos iterativos de engenharia e calibragem, sintetizados no Quadro 3.1.

**Quadro 3.1 – Ciclos Iterativos de *Design Science Research* Aplicados ao Artefato**

| Ciclo DSR | Foco Principal | Evidências e Retornos Obtidos | Refinamentos Implementados no Artefato |
| :--- | :--- | :--- | :--- |
| **Ciclo 1: Concepção e Prototipação** | Arquitetura híbrida inicial (Socrático + RAG + PDF + Firestore). | Testes internos revelaram aumento de latência (3,5 s a 4,8 s/turno) e ruído conceitual ao acionar RAG nos turnos iniciais de ideação. | Desacoplamento entre o orquestrador socrático e a busca vetorial; separação entre Diálogo Pós-Estratégia ($k=3$) e Consultoria Estrita ($T=0,0$); vetorização de 21 obras (5.839 fragmentos). |
| **Ciclo 2: Calibragem Pedagógica e Tipográfica** | Clareza linguística, exequibilidade dos planos gerados e qualidade do PDF. | Sessões preliminares e reuniões de orientação apontaram jargões herméticos nos *prompts*, referências implícitas a TCCs em cronogramas, barreiras de acesso a dados e quebras de palavras no PDF. | Tom didático e acessível; etapas neutras e universais no cronograma; incentivo explícito a bases de dados abertas; algoritmo de reconciliação textual (`corrigir_palavras_quebradas`) e proteção de preposições curtas no PDF. |
| **Ciclo 3: Autoauditoria Metodológica e Resiliência** | Rigor científico do plano gerado e estabilidade para coleta ampliada. | Auditoria de um PDF gerado pelo próprio módulo RAG Estrito apontou mistura entre cronograma/revisão bibliográfica e método; testes sob carga registraram cortes em anexos > 4.000 caracteres e erros `HTTP 503`. | Inclusão de campo explícito para **Hipótese Norteadora e Baseline Comparativo**; separação rigorosa entre método e cronograma; ampliação do leitor de auditoria para 80.000 caracteres ($k=8$ e parecer em 5 seções); *retry* com espera progressiva, *fallback* para `gemini-3.8-flash`, cache de PDF e persistência atômica. |

Fonte: Elaborado pelo autor (2026).

Cada ciclo de avaliação retroalimentou diretamente o código-fonte e a engenharia de *prompts* descritos no Capítulo 4. Destaca-se, em especial, o Ciclo 3, no qual a submissão de um Documento Estratégico gerado pelo Módulo 1 à auditoria do Módulo 2 (ancorado em WAZLAWICK, 2014) permitiu detectar e corrigir uma fragilidade estrutural no próprio *template* gerador de propostas, antes da aplicação ampliada do experimento.

## 3.2 Delineamento Experimental Intrassujeito e Participantes

Para avaliar o impacto real do artefato na transição entre uma ideia inicial difusa e um plano de pesquisa estruturado, adotou-se um **delineamento experimental intrassujeito** (*within-subject*, do tipo pré-teste e pós-teste com grupo único). Nesse desenho, cada participante atua como seu próprio controle: mensuram-se sua clareza conceitual, autopercepção metodológica e formulação temática imediatamente antes da interação com o agente (pré-teste) e comparam-se tais registros com as respostas e com o Documento Estratégico produzido ao final da sessão (pós-teste). Conforme discutido por Wazlawick (2014) e Gil (2017), a comparação intrassujeito reduz a interferência de diferenças individuais de repertório prévio e mostra-se adequada a estudos de intervenção educacional em turmas reais, nos quais restringir o acesso de um grupo controle à ferramenta pedagógica poderia acarretar desvantagem acadêmica.

O público-alvo principal é composto por estudantes de graduação vinculados aos cursos do Centro de Informática da Universidade Federal de Pernambuco (CIn/UFPE) — abrangendo Ciência da Computação, Engenharia da Computação, Sistemas de Informação e Inteligência Artificial — convidados por meio do ambiente virtual da disciplina de Metodologia Científica, listas institucionais e divulgação acadêmica direta. Como o módulo de ideação socrática e geração do Documento Estratégico opera independentemente da base específica de Computação, o formulário também contempla a categoria "Outro" para estudantes de outras áreas ou egressos que desejem testar a ferramenta, permitindo analisar separadamente os recortes por perfil sem comprometer a homogeneidade da amostra principal do CIn/UFPE.

Sob a perspectiva ética, a participação é estritamente voluntária, precedida de termo de esclarecimento na página de abertura do formulário informando os objetivos acadêmicos da pesquisa, a garantia de análise agregada e anonimizada dos resultados e o canal de contato com o pesquisador. O consentimento livre e esclarecido é registrado antes do acesso às perguntas iniciais. Para viabilizar o pareamento confidencial entre as respostas do formulário eletrônico e os registros da sessão armazenados no Google Cloud Firestore, solicita-se que o participante informe o mesmo identificador (e-mail ou matrícula) nos dois ambientes.

## 3.3 Variáveis Controladas e Protocolo de Coleta de Dados

De forma a isolar o efeito da mediação pelo agente inteligente e evitar que discrepâncias prévias de formação distorçam a leitura dos ganhos metodológicos, o protocolo controla quatro variáveis de caracterização discente logo na abertura do experimento:

1. **Curso de vínculo:** Ciência da Computação, Engenharia da Computação, Sistemas de Informação, Inteligência Artificial ou Outro;
2. **Estágio inicial de clareza sobre o tema de pesquisa:** classificado em quatro níveis ordenados — *Nível 0* (ausência total de ideia / "página em branco"), *Nível 1* (afinidade apenas com grande área, sem tema definido), *Nível 2* (assunto genérico, sem recorte científico) e *Nível 3* (tema já esboçado, buscando definição metodológica);
3. **Principal obstáculo percebido no momento:** dificuldade de identificar viabilidade científica, confusão entre desenvolvimento de software e pesquisa científica, desconhecimento de lacunas abertas na literatura ou indecisão entre múltiplos interesses;
4. **Experiência prévia com pesquisa científica:** variável binária distinguindo discentes sem experiência anterior (primeiro contato) daqueles com vivência prévia em Iniciação Científica (PIBIC/PIBITI) ou publicação de artigo.

O procedimento experimental completo foi operacionalizado em um fluxo contínuo composto por três etapas sequenciais integradas entre o formulário eletrônico (*Google Forms*) e a aplicação web do agente (*Streamlit Cloud*), conforme resumido no Quadro 3.2.

**Quadro 3.2 – Estrutura do Protocolo e dos Instrumentos de Coleta em Três Etapas**

| Etapa do Protocolo | Instrumento / Ambiente | Dados Coletados | Natureza e Escala |
| :--- | :--- | :--- | :--- |
| **Etapa 1: Perfil e Diagnóstico Pré-Uso** | Formulário eletrônico (Seção 1) | Variáveis de perfil (4 questões); autopercepção pré-uso (3 assertivas); ideia inicial de pesquisa (1 questão aberta). | Categórica; Likert (1 a 5); Textual dissertativa. |
| **Etapa 2: Interação Mediada com o Artefato** | Aplicação web (`app.py`) + Google Cloud Firestore | Identificador da sessão; escolhas por turno (botões 1–4 ou texto livre); Documento Estratégico gerado; consultas pós-estratégia ao módulo RAG e fontes citadas; carimbos temporais. | Telemetria estruturada e logs completos no Firestore. |
| **Etapa 3: Pós-Uso e Aceitação Tecnológica** | Formulário eletrônico (Seção 3) | Identificador para pareamento; Ideação e Desbloqueio (4 itens); Utilidade Percebida – TAM (3 itens); Facilidade de Uso Percebida – TAM (2 itens); Rigor e Fundamentação RAG (3 itens); avaliação qualitativa e sugestões (1 questão aberta). | Likert (1 a 5) em 12 assertivas; Textual dissertativa. |

Fonte: Elaborado pelo autor (2026).

Na **Etapa 1**, antes de qualquer contato com o agente, o participante registra sua autopercepção metodológica inicial em três assertivas de escala Likert de cinco pontos (variando de *1 – Discordo totalmente* a *5 – Concordo totalmente*): facilidade para transformar uma ideia geral em pergunta científica viável; clareza para distinguir o desenvolvimento de um *software* da formulação de um problema de pesquisa; e capacidade percebida para escolher uma metodologia de validação adequada. Em seguida, descreve livremente sua ideia ou área inicial de interesse (registro pré-teste).

Na **Etapa 2**, após acessar o *link* do agente a partir do próprio formulário e autenticar-se com seu e-mail ou matrícula, o estudante percorre o diálogo socrático adaptativo (PAUL; ELDER, 2006), selecionando uma das quatro alternativas metodológicas ou inserindo respostas próprias até consolidar o Documento Estratégico e exportá-lo em PDF. Como instrução adicional do protocolo, solicita-se que o participante formule ao menos uma ou duas perguntas no *chat* pós-estratégia (apoiado em RAG) para observar a fundamentação explícita nos manuais de metodologia científica (LEWIS et al., 2020). Toda a trilha conversacional é gravada automaticamente no Firestore.

Na **Etapa 3**, imediatamente após concluir a interação, o participante retorna ao formulário para responder a doze assertivas em escala Likert de cinco pontos distribuídas em quatro blocos analíticos: (i) **Capacidade de Ideação e Desbloqueio** (4 itens avaliando saída da página em branco, utilidade das quatro opções por rodada, ampliação de perspectivas e distinção entre desenvolvimento de *software* e pesquisa científica); (ii) **Utilidade Percebida (PU)**, adaptada do Modelo de Aceitação Tecnológica (DAVIS, 1989) (3 itens avaliando consistência do PDF para discussão com orientador, segurança metodológica nos próximos passos e redução de tempo e ansiedade); (iii) **Facilidade de Uso Percebida (PEOU)** (DAVIS, 1989) (2 itens avaliando intuitividade da interface e adequação do tempo de resposta); e (iv) **Rigor, Citação e Fundamentação do RAG** (3 itens avaliando o impacto da citação formal dos manuais na confiança da resposta, o rigor técnico sem superficialidade e o auxílio prático para condução e validação da pesquisa). Ao final, uma questão aberta recolhe a opinião qualitativa sobre a ideia gerada e sugestões de aprimoramento.

## 3.4 Critérios Estruturados de Avaliação da Maturidade Metodológica

Em complemento às métricas perceptivas respondidas pelos próprios estudantes, a pesquisa adota uma **ficha estruturada de critérios avaliativos** para mensurar objetivamente o salto de maturidade conceitual entre a ideia inicial registrada na Etapa 1 (pré-teste) e o Documento Estratégico produzido na Etapa 2 e persistido no Firestore (pós-teste). Fundamentados nas exigências de formulação científica em Computação estabelecidas por Wazlawick (2014) e Berndtsson et al. (2008), bem como nas diretrizes de escrita técnica de Dugan Jr. e Polanski (2006), definiram-se quatro critérios avaliados em escala ordinal de 1 a 5 pontos, descritos no Quadro 3.3.

**Quadro 3.3 – Ficha Estruturada de Critérios Avaliativos de Maturidade Metodológica**

| Critério Avaliativo | Nível 1 (Incipiente) | Nível 3 (Intermediário) | Nível 5 (Rigoroso / Exequível) |
| :--- | :--- | :--- | :--- |
| **C1: Delimitação do Problema** | Tema genérico ou vago sem contexto nem fronteira clara de investigação. | Tema parcialmente delimitado, porém com pergunta de pesquisa ainda ampla ou imprecisa. | Problema específico, contextualizado e formalizado em pergunta norteadora clara e investigável. |
| **C2: Testabilidade da Hipótese** | Apenas descrição de funcionalidade ou produto de *software*, sem hipótese científica. | Hipótese ou objetivo esboçado, mas sem critério explícito de refutação ou *baseline*. | Hipótese formal e falseável, acompanhada de *baseline* comparativo e critério objetivo de validação. |
| **C3: Viabilidade e Procedimentos** | Não especifica método, fontes de dados, ferramentas nem métricas de avaliação. | Menciona técnicas ou bases gerais, porém sem detalhar protocolo ou métricas de validação. | Delineamento metodológico claro e distinto do cronograma, especificando dados, métricas e etapas de teste. |
| **C4: Mapeamento de Riscos** | Não antecipa limitações técnicas, dificuldades de acesso a dados ou riscos de execução. | Cita riscos genéricos sem apresentar medidas concretas de mitigação. | Identifica gargalos reais de execução e define estratégias objetivas de contingência e rotas alternativas. |

Fonte: Elaborado pelo autor (2026).

Para cada participante cuja sessão no Firestore possua correspondência válida com o registro do formulário, os textos do pré-teste e do pós-teste são pontuados nos quatro critérios ($C_1$ a $C_4$), obtendo-se o escore médio pré-uso e pós-uso e calculando-se o ganho de maturidade metodológica segundo a Equação (1):

$$\Delta_{\text{Maturidade}} = \text{Escore}_{\text{Pós}} - \text{Escore}_{\text{Pré}}$$

## 3.5 Procedimentos de Análise e Ameaças à Validade

Os dados coletados serão consolidados por meio de *scripts* em Python integrando a planilha exportada do formulário eletrônico aos documentos JSON extraídos das coleções `conversas`, `mensagens` e `feedbacks` do Firestore, utilizando o identificador informado na Etapa 3 como chave de pareamento. A análise contemplará três frentes complementares:

1. **Análise quantitativa descritiva e comparativa:** cálculo de médias, medianas, desvios-padrão e distribuições percentuais para as três assertivas pré-uso, para os quatro blocos de aceitação e qualidade pós-uso (Ideação, PU, PEOU e Rigor RAG) e para o ganho $\Delta_{\text{Maturidade}}$ entre pré-teste e pós-teste, estratificados segundo o nível inicial de conhecimento (`Nível 0` a `Nível 3`) e a experiência prévia em pesquisa;
2. **Análise de telemetria interacional:** inspeção dos registros do Firestore para contabilizar rodadas socráticas médias, frequência de escolha das alternativas estruturadas versus respostas dissertativas livres, obras mais recuperadas pelo módulo RAG e padrões recorrentes de dúvidas metodológicas;
3. **Análise qualitativa das respostas abertas:** categorização temática dos relatos discursivos da questão final (Q26) e dos comentários opcionais na interface, visando identificar benefícios percebidos, eventuais limitações de usabilidade e pontos de evolução do sistema.

Em conformidade com as boas práticas de pesquisa experimental em Engenharia de Software (WAZLAWICK, 2014; GIL, 2017), reconhecem-se explicitamente quatro potenciais ameaças à validade do estudo e suas respectivas mitigações:

* **Validade interna (ausência de grupo de controle externo):** o desenho intrassujeito elimina variância entre grupos diferentes, mas não isola completamente efeitos de aprendizagem decorrentes apenas do ato de refletir durante o questionário. Mitiga-se esse risco combinando medidas subjetivas (Likert) com a avaliação objetiva do artefato final segundo o Quadro 3.3 e registrando toda a trilha de decisões no Firestore.
* **Viés de autopercepção e desejabilidade social:** participantes podem atribuir notas elevadas nas escalas TAM por cordialidade ou expectativa acadêmica. Essa ameaça é contrabalançada pela garantia de análise anonimizada e pelo contraste direto com a qualidade textual observada nos PDFs gerados e nas críticas abertas da Q26.
* **Validade de construção (identificação simplificada):** a autenticação por e-mail ou matrícula sem senha priorizou reduzir o atrito de acesso para testes rápidos em sala e divulgação acadêmica; caso ocorram registros duplicados pelo mesmo identificador, apenas sessões completas com Documento Estratégico gerado e pareamento inequívoco serão consideradas na análise comparativa.
* **Validade externa (generalização amostral):** embora o módulo estratégico possa atender áreas diversas, a coleta concentra-se em amostra por conveniência majoritariamente ligada ao CIn/UFPE, razão pela qual os achados serão interpretados dentro dos limites desse contexto institucional, servindo como base replicável para estudos futuros em outras instituições e cursos.

## 3.6 Síntese do Capítulo

Este capítulo apresentou o percurso metodológico que orienta o desenvolvimento e a validação do agente inteligente proposto, articulando os três ciclos práticos da *Design Science Research* ao protocolo experimental intrassujeito em três etapas. Foram detalhadas as variáveis de perfil controladas, os instrumentos de coleta pré e pós-uso baseados no modelo TAM e na qualidade percebida do RAG, bem como a ficha estruturada de critérios para mensurar o ganho de maturidade metodológica. No capítulo seguinte, detalha-se a arquitetura computacional e a implementação dos módulos que materializam o artefato avaliado.

## Referências Bibliográficas Citadas neste Capítulo

BERNDTSSON, Mikael et al. **Thesis Projects**: A Guide for Students in Computer Science and Information Systems. 2. ed. London: Springer, 2008.

DAVIS, Fred D. Perceived Usefulness, Perceived Ease of Use, and User Acceptance of Information Technology. **MIS Quarterly**, v. 13, n. 3, p. 319-340, 1989.

DUGAN JR., Robert F.; POLANSKI, Virginia G. Writing for Computer Science: A Taxonomy of Writing Tasks and General Advice. **Journal of Computing Sciences in Colleges**, v. 21, n. 6, p. 191-203, 2006.

GIL, Antonio Carlos. **Como Elaborar Projetos de Pesquisa**. 6. ed. São Paulo: Atlas, 2017.

HEVNER, Alan R. et al. Design Science in Information Systems Research. **MIS Quarterly**, v. 28, n. 1, p. 75-105, 2004.

LAKATOS, Eva Maria; MARCONI, Marina de Andrade. **Fundamentos de Metodologia Científica**. 8. ed. São Paulo: Atlas, 2017.

LEWIS, Patrick et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. In: **Advances in Neural Information Processing Systems (NeurIPS 2020)**. [S.l.: s.n.], v. 33, p. 9459-9474, 2020.

PAUL, Richard; ELDER, Linda. **The Thinker's Guide to the Art of Socratic Questioning**. Dillon Beach: Foundation for Critical Thinking, 2006.

PRODANOV, Cleber Cristiano; FREITAS, Ernani Cesar de. **Metodologia do Trabalho Científico**: Métodos e Técnicas da Pesquisa e do Trabalho Acadêmico. 2. ed. Novo Hamburgo: Feevale, 2013.

VAISHNAVI, Vijay K.; KUECHLER, William. **Design Science Research Methods and Patterns**: Innovating Information and Communication Technology. 2. ed. Boca Raton: CRC Press, 2015.

WAZLAWICK, Raul Sidnei. **Metodologia de Pesquisa para Ciência da Computação**. 2. ed. Rio de Janeiro: Elsevier / Campus, 2014.
