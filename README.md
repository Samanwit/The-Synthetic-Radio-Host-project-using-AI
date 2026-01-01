# Wikipedia to Hinglish Audio Conversation Generator

This project creates natural-sounding Hinglish (Hindi-English mix) conversations from Wikipedia articles and converts them into MP3 audio files.

## Features

- 📄 Extracts content from any Wikipedia article URL
- 🤖 Uses AI to generate natural, casual conversations between two people
- 🎙️ Converts dialogue to MP3 audio using text-to-speech
- 🇮🇳 Produces authentic Hinglish conversations with natural fillers and reactions
- ⏱️ Generates approximately 2-minute audio conversations

## Requirements

- Python 3.7+
- OpenAI API key (for conversation generation)
- Internet connection (for Wikipedia extraction and TTS)
- ffmpeg (required for audio processing with pydub)
  - **Windows**: Download from [ffmpeg.org](https://ffmpeg.org/download.html) or use `choco install ffmpeg`
  - **Linux/Mac**: `sudo apt-get install ffmpeg` or `brew install ffmpeg`
  - **Google Colab**: Automatically installed (see COLAB_SETUP.md)

## Installation

### Step 1: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Install ffmpeg (Required for Audio Processing)

**Windows:**
- Option 1: Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH
- Option 2: Using Chocolatey: `choco install ffmpeg`
- Option 3: Using winget: `winget install ffmpeg`

**Linux:**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**Mac:**
```bash
brew install ffmpeg
```

**Google Colab:**
```python
!apt-get install -y ffmpeg
```

### Step 3: Set OpenAI API Key

**Option A: Environment Variable (Recommended)**

**Windows (PowerShell):**
```powershell
$env:OPENAI_API_KEY = "your-api-key-here"
```

**Windows (Command Prompt):**
```cmd
set OPENAI_API_KEY=your-api-key-here
```

**Linux/Mac:**
```bash
export OPENAI_API_KEY="your-api-key-here"
```

**Option B: Set in Script (Temporary, for testing only)**
```python
import os
os.environ['OPENAI_API_KEY'] = 'your-api-key-here'
```

**Option C: Enter When Prompted**
The script will ask for your API key if it's not found in environment variables.

### For Google Colab

1. Upload the `wikipedia_to_hinglish_audio.py` file to your Colab notebook
2. Install dependencies in a cell:
   ```python
   !pip install beautifulsoup4 requests openai gtts pydub
   !apt-get install -y ffmpeg
   ```
3. Set your OpenAI API key:
   ```python
   import os
   os.environ['OPENAI_API_KEY'] = 'your-api-key-here'
   ```

## Usage

### Running the Script

Simply run:
```bash
python wikipedia_to_hinglish_audio.py
```

The script will:
1. **Check for API key** - If not found, it will prompt you to enter it
2. **Ask for Wikipedia URL** - Enter any Wikipedia article URL when prompted
3. **Extract content** from the Wikipedia article
4. **Generate Hinglish conversation** using AI
5. **Convert to MP3 audio** using text-to-speech
6. **Save output files** - Both MP3 and text transcript

### Example Session

```
Enter a Wikipedia article URL:
Example: https://en.wikipedia.org/wiki/Mumbai_Indians

Wikipedia URL: https://en.wikipedia.org/wiki/Mumbai_Indians

Step 1: Extracting Wikipedia content...
✓ Extracted: Mumbai Indians
...

Step 2: Generating Hinglish conversation with AI...
✓ Conversation generated

Step 3: Converting conversation to MP3 audio...
✓ Audio saved to: Mumbai_Indians_conversation.mp3
```

### Programmatic Usage

You can also import and use the functions directly:

```python
from wikipedia_to_hinglish_audio import main

# Generate conversation and audio
conversation, audio_file = main(
    wikipedia_url="https://en.wikipedia.org/wiki/Mumbai_Indians",
    output_file="mumbai_indians_conversation.mp3",
    api_key=None  # Uses OPENAI_API_KEY env var if None
)
```

## How It Works

1. **Wikipedia Extraction**: Uses Wikipedia's REST API and BeautifulSoup to extract clean text content
2. **AI Conversation Generation**: Uses OpenAI GPT to transform article content into a natural dialogue
3. **Audio Generation**: Uses Google Text-to-Speech (gTTS) to convert the conversation to MP3

## Output

The script generates:
- `hinglish_conversation.mp3` (or your specified filename): The final audio file
- `conversation_text.txt`: The generated conversation text for reference

## Example Output

The generated conversation will look like:

```
Person A: Yaar, Mumbai Indians ka team bahut strong hai na?
Person B: Haan yaar, bilkul! Unka IPL record dekh ke hi pata chal jata hai.
Person A: Arre waah, 5 times champions bane hain na?
Person B: Haan exactly! 2013, 2015, 2017, 2019, aur 2020 mein.
...
```

## Notes

- The conversation is designed to be approximately 2 minutes when spoken
- The AI is instructed to use natural Hinglish with fillers, reactions, and casual language
- Audio generation may take a few minutes depending on conversation length
- Make sure you have sufficient OpenAI API credits

## Troubleshooting

**Error: "OpenAI API key required"**
- Set the `OPENAI_API_KEY` environment variable (see Step 3 in Installation)
- Or enter it when the script prompts you
- Get your API key from: https://platform.openai.com/api-keys

**Error: "ffmpeg not found" or "Couldn't find ffmpeg"**
- Install ffmpeg following the instructions in Step 2 of Installation
- After installing, restart your terminal/command prompt
- Verify installation: `ffmpeg -version` (should show version info)

**Error: "Could not extract content from URL" or SSL Certificate errors**
- This is usually an SSL certificate verification issue on Windows
- The script will automatically retry with unverified SSL (safe for Wikipedia)
- To fix permanently:
  - Update Windows: Run Windows Update
  - Update Python certificates: `pip install --upgrade certifi`
  - Check system date/time is correct
  - If behind corporate firewall, contact IT for certificate installation
- Verify the Wikipedia URL is correct and accessible
- Check your internet connection

**Error: "No audio segments were generated successfully"**
- Check your internet connection (gTTS requires internet)
- Some text might not be compatible with TTS - try a different article
- Check if gTTS is working: `from gtts import gTTS; tts = gTTS("test"); tts.save("test.mp3")`

**Audio quality issues:**
- gTTS may have limitations with Hinglish. For better quality, consider using premium TTS services like ElevenLabs or Azure Cognitive Services
- The current implementation uses Google TTS which is free but may not perfectly handle code-switching

## License

This project is provided as-is for educational and demonstration purposes.

