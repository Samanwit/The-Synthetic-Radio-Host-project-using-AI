"""
Voice-Based Interactive Wikipedia Q&A System

This script creates an interactive voice conversation system that:
1. Takes a Wikipedia URL as input
2. Extracts and processes the content using a local LLM
3. Allows voice-based Q&A about the article
4. Responds with voice output in Hinglish

No API keys required - uses local LLM (Ollama) and free TTS/STT services.
"""

import os
import re
import requests
import sys
from typing import Optional, Tuple
from urllib.parse import unquote
import time
import urllib3

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Third-party imports
try:
    from bs4 import BeautifulSoup
    import speech_recognition as sr
    from gtts import gTTS
    from pydub import AudioSegment
    from pydub.playback import play
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Please install requirements: pip install -r requirements_voice.txt")
    raise


class WikipediaExtractor:
    """Handles extraction of clean text content from Wikipedia articles."""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.verify_ssl = True
    
    def _make_request(self, url: str, timeout: int = 10):
        """Make HTTP request with SSL verification fallback."""
        try:
            response = self.session.get(url, timeout=timeout, verify=True)
            return response
        except requests.exceptions.SSLError:
            if self.verify_ssl:
                print("\n⚠️  SSL certificate verification failed. Using unverified connection.\n")
                self.verify_ssl = False
            response = self.session.get(url, timeout=timeout, verify=False)
            return response
    
    def extract_from_url(self, url: str) -> Tuple[str, str]:
        """Extract title and content from a Wikipedia URL."""
        try:
            if 'wikipedia.org/wiki/' in url:
                title = url.split('/wiki/')[-1]
                title = unquote(title).replace('_', ' ')
            else:
                raise ValueError("Invalid Wikipedia URL format")
            
            # Get content using Wikipedia API
            content_url = f"https://en.wikipedia.org/api/rest_v1/page/html/{title.replace(' ', '_')}"
            content_response = self._make_request(content_url, timeout=10)
            
            if content_response.status_code == 200:
                soup = BeautifulSoup(content_response.text, 'html.parser')
                # Remove unwanted elements
                for element in soup.find_all(['script', 'style', 'nav', 'table', 'sup', 'cite']):
                    element.decompose()
                
                # Extract paragraphs
                paragraphs = soup.find_all('p')
                content = ' '.join([p.get_text() for p in paragraphs if p.get_text().strip()])
                
                # Clean up content
                content = re.sub(r'\s+', ' ', content)
                content = re.sub(r'\[.*?\]', '', content)  # Remove citations
                
                return title, content[:8000]  # Limit content for LLM processing
            
            raise ValueError(f"Could not extract content from URL: {url}")
            
        except Exception as e:
            raise Exception(f"Error extracting Wikipedia content: {str(e)}")


class LocalLLM:
    """Interface with local LLM (Ollama) for question answering."""
    
    def __init__(self, model: str = "llama3.2"):
        """
        Initialize local LLM.
        
        Args:
            model: Ollama model name (default: llama3.2)
                   Other options: llama3.1, mistral, phi3, etc.
        """
        self.model = model
        self.base_url = "http://localhost:11434/api/generate"
        self._check_ollama()
    
    def _check_ollama(self):
        """Check if Ollama is running and model is available."""
        try:
            # Check if Ollama is running
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code != 200:
                raise Exception("Ollama is not responding properly")
            
            # Check if model is available
            models = response.json().get('models', [])
            model_names = [m.get('name', '') for m in models]
            if not any(self.model in name for name in model_names):
                print(f"\n⚠️  Warning: Model '{self.model}' not found in Ollama.")
                print(f"   Available models: {[m.get('name') for m in models]}")
                print(f"   To download: ollama pull {self.model}")
                print(f"   Continuing anyway, but it may fail...\n")
                
        except requests.exceptions.ConnectionError:
            raise Exception(
                "\n" + "="*60 + "\n"
                "ERROR: Ollama is not running!\n\n"
                "Please install and start Ollama:\n"
                "1. Download from: https://ollama.com\n"
                "2. Install Ollama\n"
                "3. Start Ollama: ollama serve (or it auto-starts on Windows)\n"
                "4. Pull a model: ollama pull llama3.2\n"
                "5. Run this script again\n"
                + "="*60
            )
        except Exception as e:
            raise Exception(f"Error checking Ollama: {str(e)}")
    
    def _truncate_context(self, context: str, max_length: int = 3000) -> str:
        """Truncate context to avoid timeout issues."""
        if len(context) <= max_length:
            return context
        # Take first part and last part to keep important info
        half = max_length // 2
        return context[:half] + "... [content truncated] ..." + context[-half:]
    
    def answer_question(self, question: str, context: str, title: str) -> str:
        """
        Answer a question based on Wikipedia content using local LLM.
        
        Args:
            question: User's question
            context: Wikipedia article content
            title: Article title
            
        Returns:
            Answer in Hinglish
        """
        # Truncate context to avoid timeout (keep it manageable)
        truncated_context = self._truncate_context(context, max_length=3000)
        
        # Create shorter, more efficient prompt
        prompt = f"""Answer this question about a Wikipedia article in natural Hinglish (English base with Hindi phrases).

Title: {title}
Content: {truncated_context}
Question: {question}

Answer in 2-3 sentences using Hinglish. Examples: "Yaar, according to the article...", "Haan, the article says...". If info not found, say "Yaar, iska zikr article mein nahi hai."

Answer:"""

        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 150,  # Limit tokens for faster response
                    "top_p": 0.9
                }
            }
            
            # Increased timeout to 120 seconds (2 minutes) for slower systems
            print("   (This may take 10-30 seconds, please wait...)")
            response = requests.post(
                self.base_url,
                json=payload,
                timeout=120  # Increased from 30 to 120 seconds
            )
            
            if response.status_code == 200:
                result = response.json()
                answer = result.get('response', '').strip()
                if not answer:
                    return "Sorry yaar, got an empty response. Try asking differently?"
                return answer
            else:
                error_msg = f"HTTP {response.status_code}"
                if response.status_code == 404:
                    return f"Model '{self.model}' not found. Try: ollama pull {self.model}"
                return f"Sorry yaar, server error ({error_msg}). Try again?"
                
        except requests.exceptions.Timeout:
            return ("Sorry yaar, the model is taking too long. This might mean:\n"
                   "  - Your system is slow (try a smaller model like 'phi3')\n"
                   "  - Ollama is busy (wait a moment and try again)\n"
                   "  - Model not loaded (try: ollama pull " + self.model + ")")
        except requests.exceptions.ConnectionError:
            return ("Ollama connection failed. Make sure:\n"
                   "  - Ollama is running (run 'ollama serve')\n"
                   "  - Model is downloaded (run 'ollama pull " + self.model + "')")
        except Exception as e:
            error_str = str(e)
            if "timeout" in error_str.lower():
                return ("Timeout error. The model is taking too long.\n"
                       "Try: 1) Wait a moment, 2) Use a smaller model (phi3), or 3) Restart Ollama")
            return f"Error: {error_str[:100]}. Please try again."


class VoiceInterface:
    """Handles voice input and output."""
    
    def __init__(self, save_folder: str = "conversation_audio"):
        """
        Initialize voice interface.
        
        Args:
            save_folder: Folder name to save audio files
        """
        self.recognizer = sr.Recognizer()
        self.microphone = None
        self.save_folder = save_folder
        self.conversation_count = 0
        self._setup_save_folder()
        self._setup_microphone()
    
    def _setup_save_folder(self):
        """Create folder for saving audio files."""
        try:
            # Get the directory where the script is located
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.audio_folder = os.path.join(script_dir, self.save_folder)
            
            # Create folder if it doesn't exist
            if not os.path.exists(self.audio_folder):
                os.makedirs(self.audio_folder)
                print(f"✓ Created audio folder: {self.audio_folder}")
            else:
                print(f"✓ Using audio folder: {self.audio_folder}")
        except Exception as e:
            print(f"⚠️  Could not create audio folder: {e}")
            # Fallback to current directory
            self.audio_folder = self.save_folder
    
    def _setup_microphone(self):
        """Initialize microphone."""
        try:
            self.microphone = sr.Microphone()
            # Adjust for ambient noise
            print("Adjusting microphone for ambient noise... Please wait...")
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
            print("✓ Microphone ready!")
        except Exception as e:
            print(f"⚠️  Microphone setup issue: {e}")
            print("   You can still type questions instead.")
    
    def listen(self) -> Optional[str]:
        """
        Listen for voice input and convert to text.
        
        Returns:
            Transcribed text or None if failed
        """
        if not self.microphone:
            return None
        
        try:
            print("\n🎤 Listening... (speak now)")
            with self.microphone as source:
                # Listen for audio with timeout
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=10)
            
            print("   Processing speech...")
            # Use Google Speech Recognition (free, no API key needed)
            try:
                text = self.recognizer.recognize_google(audio, language='en-IN')  # type: ignore
                print(f"   ✓ Heard: {text}")
                return text
            except sr.UnknownValueError:
                print("   ⚠️  Could not understand audio. Please try again.")
                return None
            except sr.RequestError as e:
                print(f"   ⚠️  Speech recognition error: {e}")
                return None
                
        except sr.WaitTimeoutError:
            print("   ⚠️  No speech detected. Please try again.")
            return None
        except Exception as e:
            print(f"   ⚠️  Error: {e}")
            return None
    
    def _text_to_audio_file(self, text: str, temp_name: str) -> str:
        """
        Convert text to speech and save to temporary file.
        
        Args:
            text: Text to convert
            temp_name: Temporary filename
            
        Returns:
            Path to saved audio file
        """
        tts = gTTS(text=text, lang='hi', slow=False)
        temp_path = os.path.join(self.audio_folder, f"temp_{temp_name}.mp3")
        tts.save(temp_path)
        return temp_path
    
    def speak(self, answer_text: str, question_text: Optional[str] = None, wait_for_completion: bool = True):
        """
        Convert text to speech and play it.
        Uses multiple fallback methods to ensure audio plays.
        
        Args:
            answer_text: Text to speak (the answer)
            question_text: Optional question text to include in conversation file
            wait_for_completion: Whether to wait for audio playback to complete
        """
        audio_path = None
        try:
            # Save to conversation folder with timestamp
            self.conversation_count += 1
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            
            # If question is provided, create a conversation file
            if question_text:
                print(f"\n🔊 Creating conversation: Question + Answer...")
                
                # Generate question audio
                question_audio_path = self._text_to_audio_file(question_text, f"q_{self.conversation_count}")
                
                # Generate answer audio
                answer_audio_path = self._text_to_audio_file(answer_text, f"a_{self.conversation_count}")
                
                # Combine question and answer into one conversation file
                try:
                    # Load both audio files
                    question_audio = AudioSegment.from_mp3(question_audio_path)
                    answer_audio = AudioSegment.from_mp3(answer_audio_path)
                    
                    # Add a pause between question and answer (1 second)
                    pause = AudioSegment.silent(duration=1000)  # 1 second pause
                    
                    # Combine: Question + Pause + Answer
                    conversation_audio = question_audio + pause + answer_audio
                    
                    # Save combined conversation file
                    filename = f"conversation_{self.conversation_count:03d}_{timestamp}.mp3"
                    audio_path = os.path.join(self.audio_folder, filename)
                    conversation_audio.export(audio_path, format="mp3")
                    
                    print(f"   💾 Saved conversation: {filename}")
                    print(f"      Question: {question_text[:60]}...")
                    print(f"      Answer: {answer_text[:60]}...")
                    
                    # Clean up temporary files
                    try:
                        os.remove(question_audio_path)
                        os.remove(answer_audio_path)
                    except:
                        pass
                    
                except Exception as e:
                    # If combining fails (no ffmpeg), just save answer
                    print(f"   ⚠️  Could not combine audio (ffmpeg needed), saving answer only")
                    filename = f"response_{self.conversation_count:03d}_{timestamp}.mp3"
                    audio_path = os.path.join(self.audio_folder, filename)
                    # Use the answer file we already created
                    import shutil
                    shutil.move(answer_audio_path, audio_path)
                    try:
                        os.remove(question_audio_path)
                    except:
                        pass
            else:
                # Just answer, no question
                print(f"\n🔊 Speaking: {answer_text[:100]}...")
                filename = f"response_{self.conversation_count:03d}_{timestamp}.mp3"
                audio_path = os.path.join(self.audio_folder, filename)
                
                # Generate and save answer audio
                tts = gTTS(text=answer_text, lang='hi', slow=False)
                tts.save(audio_path)
                print(f"   💾 Saved: {filename}")
            
            # Try multiple playback methods, prioritizing those that can wait for completion
            played = False
            audio_duration = None
            
            # First, try to get actual audio duration (if pydub/ffmpeg available)
            try:
                audio_seg = AudioSegment.from_mp3(audio_path)
                audio_duration = len(audio_seg) / 1000.0  # Convert to seconds
            except:
                # Can't get duration, will estimate
                pass
            
            # Method 1: Try pygame (BEST - properly waits for completion)
            try:
                import pygame
                pygame.mixer.init()
                pygame.mixer.music.load(audio_path)
                pygame.mixer.music.play()
                print("   ▶️  Playing audio...")
                # Wait for playback to finish
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                pygame.mixer.quit()
                played = True
                if wait_for_completion:
                    print("   ✓ Audio playback completed")
            except ImportError:
                # pygame not installed, try next method
                pass
            except Exception as e:
                # pygame failed, try next method
                pass
            
            # Method 2: Try using pydub play (requires ffmpeg, properly waits)
            if not played:
                try:
                    play(AudioSegment.from_mp3(audio_path))
                    played = True
                    if wait_for_completion and audio_duration:
                        print(f"   ✓ Audio playback completed ({audio_duration:.1f}s)")
                except Exception as e:
                    if "ffprobe" in str(e).lower() or "ffmpeg" in str(e).lower():
                        # ffmpeg not found, try other methods
                        pass
                    else:
                        pass
            
            # Method 3: Use Windows Media Player with proper waiting
            if not played and os.name == 'nt':  # Windows
                try:
                    import subprocess
                    # Use wmplayer.exe directly for better control
                    wmplayer_path = os.path.join(os.environ.get('ProgramFiles(x86)', ''), 
                                                 'Windows Media Player', 'wmplayer.exe')
                    if not os.path.exists(wmplayer_path):
                        wmplayer_path = os.path.join(os.environ.get('ProgramFiles', ''), 
                                                    'Windows Media Player', 'wmplayer.exe')
                    
                    if os.path.exists(wmplayer_path):
                        # Use Windows Media Player directly
                        proc = subprocess.Popen([wmplayer_path, audio_path], 
                                               stdout=subprocess.DEVNULL, 
                                               stderr=subprocess.DEVNULL)
                        print("   ▶️  Playing with Windows Media Player...")
                        
                        # Wait for process or estimate duration
                        if wait_for_completion:
                            if audio_duration:
                                # Wait for actual duration + buffer
                                time.sleep(audio_duration + 1)
                            else:
                                # Estimate: ~150 words per minute, ~5 chars per word
                                estimated = max(3, len(answer_text) / 25)
                                time.sleep(estimated)
                            # Try to close the player window
                            try:
                                proc.terminate()
                            except:
                                pass
                        played = True
                    else:
                        # Fallback to start command
                        subprocess.Popen(['cmd', '/c', 'start', '', audio_path], 
                                        shell=True, 
                                        stdout=subprocess.DEVNULL, 
                                        stderr=subprocess.DEVNULL)
                        print("   ▶️  Playing with default media player...")
                        if wait_for_completion:
                            if audio_duration:
                                time.sleep(audio_duration + 1)
                            else:
                                estimated = max(3, len(answer_text) / 25)
                                time.sleep(estimated)
                        played = True
                except Exception as e:
                    # Fallback to os.startfile
                    try:
                        os.startfile(audio_path)
                        print("   ▶️  Playing with default media player...")
                        if wait_for_completion:
                            if audio_duration:
                                time.sleep(audio_duration + 1)
                            else:
                                estimated = max(3, len(answer_text) / 25)
                                time.sleep(estimated)
                        played = True
                    except:
                        pass
            
            # Method 4: Use OS default player for Mac/Linux
            if not played and os.name == 'posix':
                try:
                    import subprocess
                    subprocess.run(['open', audio_path] if sys.platform == 'darwin' 
                                 else ['xdg-open', audio_path], check=False)
                    print("   ▶️  Playing with default media player...")
                    if wait_for_completion:
                        if audio_duration:
                            time.sleep(audio_duration + 1)
                        else:
                            estimated = max(3, len(answer_text) / 25)
                            time.sleep(estimated)
                    played = True
                except Exception as e:
                    pass
            
            # Method 5: Try playsound library (optional)
            if not played:
                try:
                    from playsound import playsound
                    playsound(audio_path, block=wait_for_completion)
                    played = True
                except (ImportError, Exception):
                    pass
            
            if not played:
                # Last resort: just show the text and save the file
                print(f"\n⚠️  Could not play audio automatically.")
                print(f"   Text response: {answer_text}")
                if audio_path:
                    print(f"   Audio file saved at: {audio_path}")
                    print(f"   You can play it manually with any media player.")
                return
            
        except Exception as e:
            error_msg = str(e)
            print(f"\n⚠️  Error during audio playback: {error_msg}")
            print(f"   Text response: {answer_text}")
            if audio_path and os.path.exists(audio_path):
                print(f"   Audio file saved at: {audio_path}")
                print(f"   You can play it manually.")


def main():
    """Main interactive voice conversation loop."""
    print("=" * 60)
    print("Voice-Based Wikipedia Q&A System")
    print("=" * 60)
    print()
    
    # Step 1: Get Wikipedia URL
    print("Step 1: Enter Wikipedia Article URL")
    print("-" * 60)
    wikipedia_url = input("Wikipedia URL: ").strip()
    
    if not wikipedia_url:
        print("Error: No URL provided.")
        return
    
    if not wikipedia_url.startswith("http"):
        wikipedia_url = "https://" + wikipedia_url
    
    # Step 2: Extract content
    print("\nStep 2: Extracting Wikipedia content...")
    print("-" * 60)
    extractor = WikipediaExtractor()
    try:
        title, content = extractor.extract_from_url(wikipedia_url)
        print(f"✓ Extracted: {title}")
        print(f"  Content length: {len(content)} characters")
    except Exception as e:
        print(f"✗ Error: {e}")
        return
    
    # Step 3: Initialize LLM
    print("\nStep 3: Initializing Local LLM...")
    print("-" * 60)
    
    # Let user choose model (or use default)
    print("\nAvailable models (faster = smaller):")
    print("  1. llama3.2 (default, balanced)")
    print("  2. phi3 (fastest, smaller)")
    print("  3. mistral (fast, good quality)")
    print("  4. llama3.1 (slower, best quality)")
    
    model_choice = input("\nChoose model (1-4, or press Enter for default): ").strip()
    
    model_map = {
        "1": "llama3.2",
        "2": "phi3",
        "3": "mistral",
        "4": "llama3.1"
    }
    
    selected_model = model_map.get(model_choice, "llama3.2")
    
    if model_choice == "2":
        print("✓ Using phi3 (fastest option - good for slower systems)")
    elif model_choice == "3":
        print("✓ Using mistral (fast and good quality)")
    elif model_choice == "4":
        print("⚠️  Using llama3.1 (slower but best quality)")
    else:
        print("✓ Using llama3.2 (default)")
    
    try:
        llm = LocalLLM(model=selected_model)
        print(f"✓ LLM ready (model: {llm.model})")
        
        # Quick test to verify Ollama is responding
        print("\n🧪 Testing Ollama connection (this may take 10-20 seconds)...")
        test_answer = llm.answer_question(
            "What is 2+2?",
            "This is a test. 2+2 equals 4.",
            "Test"
        )
        if test_answer and "error" not in test_answer.lower():
            print("✓ Ollama is working! Ready to start.")
        else:
            print(f"⚠️  Test response: {test_answer}")
            print("   Ollama may be slow. Continuing anyway...")
        
        print("\n💡 Tip: First real question may take longer as model loads into memory.")
    except Exception as e:
        print(f"✗ Error: {e}")
        return
    
    # Step 4: Initialize voice interface
    print("\nStep 4: Setting up voice interface...")
    print("-" * 60)
    voice = VoiceInterface(save_folder="conversation_audio")
    
    # Step 5: Interactive conversation loop
    print("\n" + "=" * 60)
    print("🎙️  Voice Conversation Started!")
    print("=" * 60)
    print(f"\nYou can now ask questions about: {title}")
    print("\nCommands:")
    print("  - Speak your question (or type 'text' to type instead)")
    print("  - Type 'quit' or 'exit' to end")
    print("  - Type 'repeat' to hear the last answer again")
    print()
    
    last_answer = None
    conversation_count = 0
    
    while True:
        # Get user input (voice or text)
        user_input = None
        
        # Try voice input first
        if voice.microphone:
            user_input = voice.listen()
        
        # Fallback to text input
        if not user_input:
            print("\n💬 Type your question (or 'voice' to try voice again):")
            text_input = input("You: ").strip().lower()
            
            if text_input in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye! Thanks for using the system!")
                break
            elif text_input == 'voice':
                user_input = voice.listen()
            elif text_input == 'repeat' and last_answer:
                voice.speak(answer_text=last_answer, question_text=None)
                continue
            elif text_input:
                user_input = text_input
            else:
                print("Please ask a question or type 'quit' to exit.")
                continue
        
        if not user_input:
            continue
        
        # Process question
        print(f"\n🤔 Question: {user_input}")
        print("   Thinking... (this may take 10-30 seconds)")
        
        # Get answer from LLM
        try:
            answer = llm.answer_question(user_input, content, title)
            last_answer = answer
        except Exception as e:
            print(f"\n✗ Error processing question: {e}")
            print("   Try asking again or use a different question.")
            continue
        
        # Display answer
        print(f"\n💡 Answer: {answer}")
        
        # Speak answer with question included (creates conversation file)
        voice.speak(answer_text=answer, question_text=user_input, wait_for_completion=True)
        
        conversation_count += 1
        print(f"\n(Conversation #{conversation_count})")
        print("-" * 60)
        
        # Audio has completed, now ready for next input


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()

