**Planejamento — consultas em português sobre mudanças ambientais**

Preparado em 19/10/2026. Este documento define o projeto; não representa uma implementação ou resultados experimentais já obtidos. Os prompts executáveis estão em `PROMPTS_IMPLEMENTACAO.md`.

**1. Viabilidade e verificações pendentes**

As fontes informadas são suficientes para construir a solução: limites administrativos no PostgreSQL/PostGIS, mapas anuais categóricos e legenda da Coleção 11. Não é necessário treinar um modelo de imagens nem coletar dados em campo.

| Fonte | Função | Verificação necessária antes de usar |
|---|---|---|
| `sbsr.municipios` | Identificação e geometria dos municípios; vínculo com UF/região | Tipos, unicidade dos códigos, SRID real, validade das geometrias, edição da malha e codificação dos nomes |
| `sbsr.uf` | Identificação e geometria das UFs | Mesmas verificações; compatibilidade territorial com a malha municipal |
| GeoTIFFs do bucket informado | Classes anuais de cobertura e uso | Anos acessíveis, banda, CRS, transformação, resolução, NoData, códigos, grade, versão e acesso HTTP parcial |
| Legenda oficial | Códigos, hierarquia, nomes e classes beta | Arquivo exato e versão; correspondência com os valores efetivamente encontrados nos mapas |
| SerproLLM | Interpretação das perguntas e formulação da resposta | Autenticação, modelo disponível, contexto, parâmetros aceitos e formato de resposta |

A [publicação oficial da Coleção 11](https://brasil.mapbiomas.org/mapbiomas-lanca-colecao-11-de-cobertura-e-uso-da-terra/) confirma a série até 2025. Isso não comprova que todos os arquivos do espelho informado estejam acessíveis ou correspondam à mesma revisão.

O intervalo configurado é 2015–2025, inclusive, mas a disponibilidade dos onze arquivos precisa ser descoberta. O piloto usará 2015 e 2025, se ambos existirem. Não interpolar anos ausentes nem apresentar anos indisponíveis como disponíveis.

O banco, os GeoTIFFs e as credenciais do SerproLLM não foram testados neste planejamento. O host de banco informado pertence a uma rede privada; a execução precisa ocorrer em um ambiente com conectividade adequada.

**2. Integração estudada no exemplo**

Foi localizado e lido `script_exemplo/exemplo_uso_serprollm.py`, no diretório do projeto `sbsr_2027`. O exemplo mostra:

- OAuth2 com `grant_type=client_credentials`, autenticação `basic` ou credenciais no corpo, com `scope` e `audience` opcionais.
- Token Bearer e requisição a `${SERPRO_LLM_BASE_URL}/chat/completions`.
- `model`, `messages`, `temperature`, `max_tokens`, `stream=false` e leitura de `choices[0].message.content` e `usage`.
- Renovação do token após HTTP 401 e extração de resposta JSON.
- Variáveis de ambiente para URLs, cliente, segredo, modelo e parâmetros.

O modelo padrão escrito no exemplo é `gpt-oss-120b`: isso é uma configuração de exemplo, não confirmação de disponibilidade, capacidade multimodal ou permissão de uso. Este projeto utiliza somente texto.

Reutilizar o protocolo de autenticação e a forma de chamada. Aprimorar cache com `expires_in`, renovação antecipada, limites de tentativas, validação de saída e tratamento de erros sem divulgar corpos sensíveis. Manter TLS verificado; aceitar uma CA corporativa configurável, em vez de copiar a possibilidade de desativar a verificação do exemplo. Não depender de suporte nativo a ferramentas, `response_format`, JSON Schema ou listagem de modelos sem verificar o gateway. A aplicação pode orquestrar ferramentas a partir de JSON validado localmente.

**3. Pergunta científica e produto mínimo**

Pergunta: em consultas em português sobre áreas de cobertura e uso da terra, uma arquitetura que combina interpretação por LLM, plano tipado e execução determinística melhora a correção das respostas em relação a fornecer apenas documentação ou tabelas ao modelo?

Contribuições propostas: conjunto de avaliação em português, motor geoespacial com proveniência, comparação controlada das arquiteturas e registros por pergunta. Não afirmar pioneirismo ou ganhos antes da revisão bibliográfica e do experimento.

Piloto recomendado:

- Uma UF configurável; RN é uma escolha inicial possível, por já constar dos exemplos do usuário. A seleção deve considerar acesso e custo de processamento, sem escolher pela performance do LLM.
- Todos os municípios da UF selecionada para rankings dentro dela.
- Anos 2015 e 2025; expansão posterior aos demais anos efetivamente disponíveis.
- Classes iniciais inequívocas: Formação Florestal, Pastagem, Área Urbanizada e Rio/Lago/Oceano, com códigos conferidos na legenda. Outros códigos permanecem contabilizados para controle de cobertura.
- Operações: área por classe/ano; participação percentual; diferença absoluta; variação percentual; série disponível; comparação entre municípios; ranking dentro de universo explicitamente processado.
- Interface de linha de comando e API simples. Interface web fica por último e é opcional para o artigo.

Exemplos de perguntas suportadas:

1. “Qual era a área de pastagem de Riachuelo/RN em 2015, em hectares?”
2. “Quanto mudou a área urbanizada de Natal/RN de 2015 para 2025?”
3. “Quais cinco municípios do RN tiveram maior redução absoluta de Formação Florestal entre 2015 e 2025?”
4. “Qual a participação de Rio, Lago e Oceano na área observada de um município em 2025?”

Pedidos sobre causa, irregularidade, carbono, projeções futuras, eventos de inundação ou cobertura por bioma não são respondíveis apenas com essas fontes. Perguntas com “floresta”, “água”, “vegetação nativa”, “perda” ou “percentual” podem exigir esclarecimento de classe, operação ou denominador. Não chamar automaticamente redução líquida de classe de desmatamento.

**4. Arquitetura**

```mermaid
flowchart TD
    A[PostgreSQL: limites e cadastro] --> B[Snapshot territorial versionado]
    C[GeoTIFFs e legenda] --> D[Estatísticas zonais em lote]
    B --> D
    D --> E[Parquet e DuckDB: áreas e qualidade]
    Q[Pergunta em português] --> L[SerproLLM: plano estruturado]
    L --> V[Validação e resolução de entidades]
    V --> X[Executor de operações permitidas]
    E --> X
    X --> R[Resultados e evidências]
    R --> F[Resposta com números inseridos pelo servidor]
    R --> N[Explicação opcional pelo SerproLLM]
    N --> F
```

O processamento raster é feito antes das consultas. A API não percorre o raster nacional a cada pergunta. O LLM não recebe credenciais, geometrias completas, rasters nem acesso direto ao banco: recebe catálogo semântico e candidatos públicos necessários à interpretação.

O PostgreSQL de origem será utilizado somente para leitura de `sbsr.municipios` e `sbsr.uf`. Usar transação somente leitura e timeouts. Não criar tabelas, extensões, índices, usuários ou alterar registros nesse banco. As estatísticas derivadas ficam inicialmente em Parquet e DuckDB locais. Uma futura publicação em PostgreSQL exige configuração de destino própria e fica fora do piloto.

Estrutura sugerida no projeto de implementação:

```text
sbsr_2027/
  pyproject.toml
  .env.example
  .gitignore
  configs/                 # escopo, classes, políticas e modelos
  src/consultas_ambientais/
    settings.py
    sources/               # PostGIS, catálogo raster, legenda
    processing/            # estatísticas zonais, área, qualidade
    storage/               # snapshots, Parquet e DuckDB
    semantics/             # entidades, classes, planos e validação
    llm/                   # OAuth2, gateway e prompts versionados
    queries/               # operações e consultas parametrizadas
    answers/               # evidências e renderização
    evaluation/            # benchmark, comparações e análise pareada
    api.py
    cli.py
  tests/
  data/                    # fora do Git; sem credenciais
  artifacts/               # manifests e resultados revisados para publicação
  docs/
```

Não misturar a nova aplicação com o experimento SAR existente. Estes documentos foram preparados no workspace atual; a implementação deve ocorrer no projeto `sbsr_2027`, com caminhos relativos.

**5. Preparação e validade geoespacial**

**Cadastro e limites.** Descobrir os tipos reais; armazenar códigos IBGE como texto com formato validado, preservando zeros. Verificar duplicatas, vínculos município–UF, geometrias vazias/inválidas e SRID. Um SRID ausente não deve ser corrigido por adivinhação. A aparência das coordenadas não é prova do CRS.

O exemplo `SÃ£o Paulo do Potengi` sugere um problema de codificação a investigar, que pode estar nos dados, no cliente ou na apresentação. Preservar o valor original; corrigir apenas na cópia derivada quando a causa estiver demonstrada. Nunca executar conversão Latin-1/UTF-8 indiscriminada nem atualizar a origem.

Usar a mesma versão territorial para todos os anos do estudo. Registrar a edição quando conhecida e hash do snapshot. As respostas representam os mapas históricos recortados nessa malha fixa, não necessariamente o território administrativo vigente em cada ano.

**Catálogo raster.** Construir URLs com os parâmetros informados:

```text
colecao: 11
anos_candidatos: 2015..2025
base_url: https://storagegw.estaleiro.serpro.gov.br/mapbiomas
arquivo: brazil_coverage-col{colecao}_{ano}.tif
versao_esquema_catalogo: mapbiomas-catalogo-v1
```

Para cada arquivo, registrar URL, ano, CRS, grade, resolução, dtype, banda, NoData, compressão, blocos, tamanho, ETag/Last-Modified quando disponíveis e origem/revisão do produto. ETag não deve ser apresentado como SHA-256. Calcular hash de arquivos baixados e de recortes efetivamente usados. Um espelho sem vínculo verificável com a revisão oficial deve ser descrito como espelho, com essa limitação.

Testar HTTP Range com requisição limitada e leitura de uma janela. Não assumir que todo GeoTIFF seja COG nem que `Accept-Ranges` sozinho comprove leitura eficiente. Se necessário, usar download controlado ou recortes locais, com limite de disco e retomada; não iniciar download nacional integral sem dimensionamento.

**Legenda.** Importar a [legenda oficial da Coleção 11](https://brasil.mapbiomas.org/wp-content/uploads/sites/3/2026/08/CodigosDeLegenda_LegendCodes_MapBiomas_Brazil_Collection11_PDF.pdf) e, quando acessível, o [CSV oficial](https://brasil.mapbiomas.org/wp-content/uploads/sites/3/2026/08/legend_code_mapbiomas_brazil_collection_11.csv). Manter fonte, hash, data, idioma, hierarquia e marcação beta. O PDF tem prioridade para conferir divergências de transcrição de nomes ou níveis.

Representar a hierarquia sem dupla contagem: uma consulta a um grupo usa a união dos códigos de classes compatíveis, não soma áreas do pai com as dos filhos. Não inferir que todos os códigos agregados apareçam como pixels. Código desconhecido deve produzir um problema explícito de qualidade; não descartá-lo silenciosamente nem mapear automaticamente como zero. Grupos como “vegetação nativa” precisam de definição documentada própria; ficam fora da primeira versão se não houver correspondência inequívoca.

**Áreas.** Calcular área física por célula, ponderada pela fração de interseção com o limite. Não usar universalmente `quantidade_de_pixels × 900 m²`: uma grade em graus não possui área física constante. Operar em blocos/janelas e usar a resolução original, sem overviews que alterem estatísticas de classes.

A implementação deverá selecionar e registrar o método a partir do CRS real. Em grade geográfica regular, usar pesos de área física por célula/linha compatíveis com o elipsoide do CRS, com validação em recortes pequenos; em grade projetada, verificar unidades e propriedades da projeção antes de usar área cartesiana. Um caminho possível é combinar frações de cobertura do exactextract com pesos geodésicos, validados por interseções explícitas. A fração calculada no espaço da grade e os pesos por célula introduzem uma aproximação a documentar. Não chamar o resultado de medida exata do terreno.

Preservar as classes e a grade nativas. Quando um alinhamento for realmente necessário, registrar transformação e usar reamostragem categórica adequada, sem interpolação bilinear de códigos. Conferir alinhamento antes de diferenças espaciais. Estatísticas marginais de área não exigem matriz de transições, mas precisam de suporte espacial comparável.

**Qualidade e comparabilidade.** Registrar área observada, área não observada/NoData, cobertura do raster, classes desconhecidas, método e status de processamento. Distinguir classe ausente em recorte processado (zero real) de município/ano não processado (ausência de informação). Para comparações temporais, usar a interseção das máscaras válidas dos anos envolvidos, calculada em lote para os pares publicados; se isso não for possível, bloquear a comparação rigorosa e informar a limitação. Não subtrair áreas anuais com suportes diferentes como se fossem diretamente comparáveis.

Manter resultados anuais completos e resultados dos pares comparáveis separadamente. O piloto materializa o par 2015–2025; comparações adicionais só ficam disponíveis depois de materializadas. Rankings precisam de cobertura completa do universo consultado para ambos os anos. Não apresentar ranking nacional se apenas uma UF foi processada. Uma consulta à UF usa estatística calculada no polígono da UF; uma soma de municípios deve ser identificada como tal e não silenciosamente substituída por ela.

**6. Modelo de dados derivado e operações**

| Objeto lógico | Conteúdo principal |
|---|---|
| `territorios` | Tipo, código, nome original/apresentação, UF, região, versão e hash da geometria |
| `classes` | Código, nome, pai, folhas compatíveis, aliases, fonte e beta |
| `fontes_raster` | Arquivo/ano/revisão, metadados e identificadores de conteúdo |
| `areas_anuais` | Território, ano, classe, área em ha, suporte e execução |
| `areas_comparaveis` | Território, par de anos, classe, áreas inicial/final no suporte comum |
| `qualidade_processamento` | Coberturas, áreas válidas/inválidas, status e diagnósticos |
| `execucoes` | Configurações, versões, hashes, métodos e tempo |
| `perguntas_resultados` | Plano, status, evidências, resposta, modelo e avaliação |

Chaves incluem coleção/revisão, versão territorial e método, além de território/ano/classe. Impedir mistura acidental de execuções e revisões.

Fórmulas do contrato:

```text
area_km2 = area_ha / 100
delta_ha = area_final_ha - area_inicial_ha
reducao_liquida_ha = max(0, area_inicial_ha - area_final_ha)
variacao_percentual = 100 * delta_ha / area_inicial_ha
participacao_percentual = 100 * area_classe_ha / area_observada_ha
delta_participacao_pp = participacao_final - participacao_inicial
```

Base inicial zero torna a variação percentual indefinida: retornar `null` e explicação, nunca infinito ou zero artificial. Participação e variação são medidas diferentes; o denominador deve acompanhar a resposta. Perda bruta e ganho bruto exigem matriz de transição pixel a pixel e não podem ser deduzidos dessas fórmulas. A matriz fica como extensão posterior.

Usar números não arredondados para calcular e ordenar. Arredondar só para apresentação. Desempatar rankings por código territorial e documentar o tratamento de empates.

**7. Plano estruturado, resolução e evidências**

O LLM devolve um objeto tipado com operação, território/escopo, classe ou termo a resolver, anos, métrica, unidade, direção e limite. Campos do usuário ainda ambíguos permanecem ambíguos: o modelo não escolhe um município homônimo, um código de classe ou um denominador por conveniência.

Resolver entidades por código, nome normalizado e UF; usar candidatos quando houver dúvida. Registrar a resolução, mantendo a grafia original. Classificar o pedido como `respondida`, `precisa_esclarecimento`, `fora_do_escopo`, `dados_indisponiveis` ou `erro_tecnico`; essas saídas não são intercambiáveis.

Validar sintaxe e semântica localmente. Executar apenas operações enumeradas, implementadas por funções e SQL parametrizado. O modelo não produz SQL executável, nomes livres de tabelas, expressões Python, URLs arbitrárias ou comandos de shell.

Cada resposta contém:

- Texto em português e valores inseridos pelo servidor a partir do resultado calculado.
- Tabela/JSON com valores, unidades, território, classe, anos e denominador.
- Coleção/revisão, versão territorial, método de área e qualidade do suporte.
- Identificador da consulta, plano executado, identificadores das fontes e execução.
- Esclarecimento ou limitação quando aplicável.

No MVP, a frase quantitativa é renderizada por template. Uma explicação opcional do LLM só é publicada se suas referências a fatos estruturados forem válidas; se falhar, usar o template. Não alegar ausência universal de alucinações: a interpretação da pergunta também pode estar errada, mesmo com números calculados corretamente. Avaliar resposta ponta a ponta.

**8. Desenho experimental para o artigo**

Comparação mínima com o mesmo modelo e as mesmas perguntas:

| Condição | Informações e mecanismos | O que testa |
|---|---|---|
| A — Documentação | Legenda, escopo e instruções; sem áreas calculadas | Conhecimento/abstenção sem evidência numérica |
| B — Tabelas no contexto | Documentação + tabelas com todos os fatos necessários; sem execução de ferramentas | Cálculo e seleção de evidências pelo LLM |
| C — Plano e executor | Documentação + resolução + operações determinísticas + resposta verificada | Arquitetura proposta |

A comparação principal é C versus B. A condição A é diagnóstica, não uma competição equivalente em disponibilidade de dados. Se houver recuperação documental por busca, descrevê-la e implementá-la; não chamar apenas inserir um texto no prompt de RAG. Uma quarta condição sem verificador pode ser adicionada para separar efeito da execução e da renderização.

Todas as condições devem permitir a mesma política de esclarecimento. Limitar a tarefa principal a consultas cujos fatos caibam no contexto de B; garantir que o pacote de B não contenha a resposta já calculada para a pergunta. Separar um teste de escala para rankings/contextos maiores. Qualquer expansão do catálogo ou truncamento deve ser registrado e comparado de forma transparente.

Conjunto inicial proposto: 40 casos de desenvolvimento e 120 casos de teste, configuráveis conforme orçamento, agrupados por famílias de consulta. Cobrir áreas, diferenças, participações, rankings, unidades, base zero, classes hierárquicas, homônimos, erros de escrita, pedidos ambíguos, anos indisponíveis e perguntas fora do escopo. Incluir paráfrases naturais em português. Os quantitativos são metas de desenho, não garantia de poder estatístico.

Cada caso possui `case_id`, `family_id`, pergunta, decisão esperada, plano canônico e resposta de referência. A IA pode sugerir paráfrases, mas não validar sozinha o gabarito. Calcular referências por caminho independente do executor de produção para as operações principais; verificar também recortes sintéticos e pequenos recortes reais. Uma comparação com estatísticas publicadas pelo MapBiomas é uma verificação externa adicional quando malha, classe, versão e método forem compatíveis, não requisito para funcionar.

Separar famílias/paráfrases e, quando possível, territórios entre desenvolvimento e teste; congelar o teste antes de ajustar prompts. Não selecionar modelo ou prompt pelo resultado no teste. Registrar versão do modelo efetivamente retornada quando houver, parâmetros, hashes dos prompts e snapshots. `temperature=0` não garante repetibilidade absoluta; fazer repetições limitadas em uma amostra ou registrar essa limitação.

Desfecho primário: acerto ponta a ponta, incluindo status, território, classe, anos, operação, unidade, valores e ordenação. Definir tolerância numérica por unidade e arredondamento antes de ver os resultados; erros técnicos contam como falha no denominador principal. Desfechos secundários: erro absoluto, validade do plano, qualidade da abstenção/esclarecimento, fidelidade da resposta aos fatos, latência, uso de tokens e cobertura respondida. Não usar apenas similaridade textual nem o mesmo LLM como juiz exclusivo.

Comparar a diferença de acerto C−B nos mesmos casos. Quando houver múltiplas paráfrases/casos dependentes por família, reamostrar as famílias mantendo os pares entre condições; propor 10.000 réplicas com seed fixa e informar o número de famílias independentes. Se existir dependência territorial adicional, reportá-la e fazer sensibilidade por território quando o tamanho permitir. Não tratar paráfrases como observações independentes. Não confundir incerteza das respostas do sistema com a acurácia temática dos mapas de cobertura.

Salvar respostas e decisões individuais para permitir reanálise; nunca publicar segredos, URLs assinadas ou dados de autenticação nos artefatos.

**9. Etapas e critérios de conclusão**

| Etapa | Entrega | Critério |
|---|---|---|
| 0 | Estrutura e contratos | Configuração sem segredos, escopo e decisões registrados |
| 1 | Diagnóstico de fontes | Relatório distingue verificado, indisponível e pendente |
| 2 | Legenda e catálogo semântico | Códigos/hierarquia versionados e ambiguidades explícitas |
| 3 | Piloto geoespacial | Áreas e qualidade validadas em recortes conhecidos e reais |
| 4 | Motor determinístico | Operações e evidências reproduzíveis sem LLM |
| 5 | SerproLLM e interpretação | OAuth2, plano validado e tratamento correto de ambiguidades |
| 6 | API/CLI e demonstração | Pergunta → resultado verificável, exportação e rastreabilidade |
| 7 | Benchmark e análise | Gabarito independente, teste congelado e comparações pareadas |
| 8 | Material científico | Tabelas/figuras/artigo derivados dos resultados reais |

Não lançar lote nacional antes de medir tempo, memória, I/O e disco do piloto. Expandir com cache, retomada, chaves idempotentes e relatório de cobertura. Se uma dependência real estiver inacessível, avançar com contratos e testes sintéticos identificados, sem declarar integração real como validada.

**10. Prazo, escopo e fontes**

As [normas consultadas do SBSR 2027](https://proceedings.science/cfp/sbsr-2027?lang=pt-br) informam prazo de 30/10/2026 e artigo de até quatro páginas, incluindo referências. Considerando 19/10/2026, a escolha viável é um estudo delimitado, com piloto territorial e comparação principal C versus B. Não é necessário cobrir todo o Brasil para avaliar a arquitetura; declarar o recorte é necessário.

A página de organização indicada não foi recuperada pelo navegador nesta sessão. Ela não foi usada para inferir exigências de submissão. As normas recuperadas não estabelecem, no texto consultado, uma regra específica de autoria com IA; não inventar essa regra e verificar exigências adicionais no momento da submissão. Apoio de IA não substitui a revisão autoral de dados, referências e conclusões.

Credenciais devem existir somente em configuração local excluída do Git ou cofre de segredos. Este planejamento não reproduz host, usuário ou senha recebidos na conversa. A implementação deve usar os nomes de variáveis, com valores fornecidos localmente. As fontes técnicas abaixo sustentam as opções de implementação, não resultados do futuro experimento:

- [MapBiomas — cobertura, legenda e acessos](https://brasil.mapbiomas.org/iniciativas-e-produtos/cobertura-e-uso-da-terra/cobertura-30m/cobertura/).
- [Legenda Coleção 11](https://brasil.mapbiomas.org/wp-content/uploads/sites/3/2026/08/CodigosDeLegenda_LegendCodes_MapBiomas_Brazil_Collection11_PDF.pdf).
- [Rasterio — leitura por janelas](https://rasterio.readthedocs.io/en/stable/topics/windowed-rw.html).
- [exactextract — frações e pesos por área](https://isciences.github.io/exactextract/operations.html).
- [pyproj — cálculo geodésico](https://pyproj4.github.io/pyproj/stable/api/geod.html).
- [SciPy — reamostragem pareada](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
- [SBSR — normas de submissão](https://proceedings.science/cfp/sbsr-2027?lang=pt-br).
