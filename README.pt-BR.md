# Video Clipper: cortes de podcast em português

Transforma um vídeo longo em cortes verticais (1080x1920) com título, legenda palavra por palavra e quem fala sempre
enquadrado. É um fork de [justkalesh/video-clipper-skill](https://github.com/justkalesh/video-clipper-skill), criado
por justkalesh, com a mesma licença MIT. O que mudou está no começo do [README.md](README.md); como cada parte
funciona por dentro também está lá, em inglês. Aqui fica só o uso.

O envio automático **não é usado**: a skill entrega o arquivo e o texto do post, você aprova e posta.

## Instalar

Precisa de Python 3.10+, ffmpeg e Node.js 18+ no PATH. Uma vez só:

```bash
git clone https://github.com/siqueiraln/video-clipper-skill.git ~/.claude/skills/video-clipper
cd ~/.claude/skills/video-clipper
python3 -m venv ~/.video-clipper/venv
source ~/.video-clipper/venv/bin/activate
python scripts/setup.py --install --with-whisper
```

No Ubuntu/Debian, se o `python3 -m venv` reclamar de `ensurepip`: `sudo apt install python3-venv`. Sem sudo, use o
[uv](https://docs.astral.sh/uv/) no lugar dessa linha: `uv venv --seed ~/.video-clipper/venv`.

O `setup.py` baixa o que falta, inclusive o detector de rosto, e mostra `[ok]` em cada item obrigatório. Os três
itens de YouTube podem ficar em `[--]`.

## Suas escolhas

Crie `~/.video-clipper/settings.local.md` só com o que você quer diferente do [`settings.md`](settings.md), que explica
cada opção. Esse arquivo fica fora do repositório; é o lugar da sua marca e dos caminhos da sua máquina.

````markdown
```yaml
clip_format: topic            # imagem do assunto em cima, faixa com o título, quem fala embaixo
max_length_s: 180
spoken_language: pt
caption_language: native
transcript_source: whisper
watermark: /caminho/da/sua/marca.png
output_folder: ~/Videos/cortes
upload_to: none
post_platforms: [tiktok]
```
````

Para guardar tudo em outra pasta, defina `VIDEO_CLIPPER_HOME` antes de instalar e troque `~/.video-clipper` por ela.

## Usar com o Claude

Abra uma sessão nova do Claude Code e peça: *"faz um corte de 12:30 a 13:40 deste arquivo"* ou *"acha os melhores
momentos deste podcast"*, com o link ou o arquivo. No formato `topic`, mande também a imagem do assunto.

## Usar pelos comandos

Exemplo com um arquivo local, do segundo 750 ao 820 (os tempos são em segundos do arquivo original):

```bash
cd ~/.claude/skills/video-clipper
source ~/.video-clipper/venv/bin/activate
VIDEO=~/Videos/podcast.mp4; INICIO=750; FIM=820

ID=$(python scripts/fetch.py info "$VIDEO" | python -c "import json,sys; print(json.load(sys.stdin)['id'])")
BASE="${VIDEO_CLIPPER_HOME:-$HOME/.video-clipper}"; RUN="$BASE/runs/$ID"
python scripts/fetch.py video "$VIDEO"
python scripts/fetch.py audio "$VIDEO"
python scripts/transcript.py whisper "$RUN/audio.m4a" --out "$RUN" --model large-v3 --lang pt
python scripts/settings.py --out "$RUN/settings.json"

FONTE=$(ls "$BASE/workspace/public/source/$ID".*)
python scripts/analyze_shots.py "$FONTE" $INICIO $FIM "$RUN/shots_1.json" --settings "$RUN/settings.json"
python scripts/build_clip.py --run "$RUN" --shots "$RUN/shots_1.json" --start $INICIO --end $FIM --id 1 \
  --title "Quem é e o que aconteceu" --image ~/Videos/assunto.jpg \
  --settings "$RUN/settings.json" --out "$RUN/clip_1.json"
python scripts/render.py "$RUN/clip_1.json" --settings "$RUN/settings.json" --out-dir ~/Videos/cortes --video-id "$ID"
```

- O texto falado, com os tempos, fica em `$RUN/transcript.txt`.
- Palavra errada na legenda (nome, gíria): `build_clip.py --list-words` mostra as palavras do trecho e um arquivo
  `.tokens.txt` corrige. O formato está em [`references/captions.md`](references/captions.md).
- A imagem de cima é cortada em 1080x460. `--image-focus "50% 20%"` escolhe o pedaço que fica (horizontal, vertical).
- Edição mais viva (melhor frase na abertura, pausas cortadas, várias imagens, zoom, efeitos de som, palavras do título
  em outra cor): `--edit edicao.json`. O formato está em [`references/editing.md`](references/editing.md).
- Imagem de outra pessoa: confira autor e licença antes e ponha o crédito na legenda do post (as licenças CC BY exigem).
- Antes de aprovar, veja a folha de conferência em `_data/checks/`, dentro da pasta de saída.

Como escolher o momento, escrever o título e não mudar o sentido da fala:
[`references/picking-moments.md`](references/picking-moments.md).
