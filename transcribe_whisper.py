import whisper
import os
from pathlib import Path
from tqdm import tqdm

def transcribe_dataset(input_dir, model_size="large"):
    """
    Přepíše všechny audio soubory v adresářové struktuře MALE/FEMALE.
    
    Args:
        input_dir: Cesta k hlavnímu adresáři obsahujícímu MALE a FEMALE složky
        model_size: Velikost Whisper modelu (default: large)
    """
    
    print(f"Načítám Whisper model '{model_size}'...")
    model = whisper.load_model(model_size)
    print("Model načten!\n")
    
    input_path = Path(input_dir)
    
    # Najdi všechny audio soubory v MALE a FEMALE složkách
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    audio_files = []
    
    for subfolder in ['MALE', 'FEMALE']:
        subfolder_path = input_path / subfolder
        if subfolder_path.exists():
            for ext in audio_extensions:
                audio_files.extend(subfolder_path.glob(f'*{ext}'))
    
    if not audio_files:
        print("Nebyly nalezeny žádné audio soubory!")
        return
    
    print(f"Nalezeno {len(audio_files)} audio souborů k přepisu\n")
    
    # Zpracování každého souboru
    for audio_file in tqdm(audio_files, desc="Přepisuji soubory"):
        # Cesta k výstupnímu txt souboru (stejný název, .txt přípona)
        txt_file = audio_file.with_suffix('.txt')
        
        # Přeskoč, pokud už txt existuje (volitelně)
        if txt_file.exists():
            print(f"Přeskakuji {audio_file.name} - přepis už existuje")
            continue
        
        try:
            # Přepis
            result = model.transcribe(
                str(audio_file),
                language="en",
                fp16=True,  # využití GPU pokud je dostupná
                verbose=False
            )
            
            # Uložení textu
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write(result["text"].strip())
            
            print(f"✓ {audio_file.name} -> {txt_file.name}")
            
        except Exception as e:
            print(f"✗ Chyba při zpracování {audio_file.name}: {str(e)}")
    
    print("\n=== Přepis dokončen! ===")


if __name__ == "__main__":
    # NASTAV CESTU K HLAVNÍMU ADRESÁŘI
    input_directory = "./data/source_data"  # <<<--- ZMĚŇ TUTO CESTU
    
    # Spuštění přepisu
    transcribe_dataset(input_directory, model_size="large")
