# Harmoniza AI

Editor visual de melodias e divisão de vozes: escreva notas coloridas num piano-roll, veja os intervalos, gere a segunda e a terceira voz e ouça com piano, cordas ou coral. Exporta PNG e PDF.

O app é uma página estática (`index.html`), sem etapa de build. Para rodar no computador: `python3 -m http.server` nesta pasta e abra http://localhost:8000.

Os projetos ficam salvos só no navegador de cada pessoa.

## Entrada da melodia
`Nova música` aceita três caminhos, todos analisados no próprio aparelho (o áudio não é enviado):
- **Cantar**: só a voz, com metrônomo opcional.
- **Escolher o áudio da música**: separa a voz dos instrumentos e lê a melodia, o tom, o andamento e os acordes.
- **Ouvir a música tocando**: pelo microfone ou, no computador, por uma aba do navegador.

`escuta/motor.js` faz a análise (sem dependências), `escuta/worker.js` roda fora da tela principal e baixa o separador de voz (35 MB) só quando ele é necessário.

## Créditos
- Separação de voz: modelo Spleeter 2 stems, da Deezer (`escuta/spleeter-LICENSE.txt`), convertido para ONNX pelo projeto sherpa-onnx
- Execução do modelo no navegador: ONNX Runtime Web, licença MIT (`vendor/ort/LICENSE.txt`)
- Piano: Salamander Grand Piano, de Alexander Holm, CC BY 3.0 (`piano/LICENCA.txt`)
- PDF: jsPDF, licença MIT (`vendor/jspdf-LICENSE.txt`)
