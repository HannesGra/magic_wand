/*
  storage.ino - saving and loading the weights in flash memory

  Flash keeps its contents without power. We reserve a piece of it by
  creating a big CONSTANT array: constants are stored in flash, next to
  the program itself. alignas(4096) makes it start exactly at a flash
  sector (4096 bytes, the smallest piece that can be erased), and its size
  is a whole number of sectors, so it shares them with nothing else.

  What we store there:
    bytes 0-3    magic number "WAND" (means: valid weights are saved here)
    bytes 4-7    number of floats    (detects a changed network size)
    bytes 8-...  w1, b1, w2, b2, one after another

  Uploading a sketch overwrites this area with zeros, so saved weights
  survive power-offs and resets, but NOT a new upload.
*/

// only used in this tab
const uint32_t SAVE_MAGIC  = 0x57414E44;   // the letters W A N D
const uint32_t N_FLOATS    = N_HIDDEN * N_INPUT + N_HIDDEN + N_OUTPUT * N_HIDDEN + N_OUTPUT;
const uint32_t SAVE_BYTES  = 8 + N_FLOATS * 4;
const uint32_t SECTOR_SIZE = 4096;
// round SAVE_BYTES up to a whole number of sectors
const uint32_t STORE_SIZE  = ((SAVE_BYTES + SECTOR_SIZE - 1) / SECTOR_SIZE) * SECTOR_SIZE;

alignas(SECTOR_SIZE) const uint8_t flashStore[STORE_SIZE] = {0};

// Copy nBytes from the flash area (starting at offset) into dest.
// "volatile" forces the program to really read the flash every time.
// Without it, the compiler could assume the array is still all zeros,
// since that's what it was given at compile time.
void readFromFlash(uint32_t offset, void* dest, uint32_t nBytes) {
  const volatile uint8_t* source = flashStore + offset;
  uint8_t* target = (uint8_t*) dest;
  for (uint32_t i = 0; i < nBytes; i++) {
    target[i] = source[i];
  }
}

// Load saved weights into w1, b1, w2, b2. Returns false if none are saved.
bool loadWeights() {
  uint32_t magic;
  uint32_t count;
  readFromFlash(0, &magic, 4);
  readFromFlash(4, &count, 4);
  if (magic != SAVE_MAGIC || count != N_FLOATS) {
    return false;
  }

  uint32_t offset = 8;
  readFromFlash(offset, w1, sizeof(w1));
  offset += sizeof(w1);
  readFromFlash(offset, b1, sizeof(b1));
  offset += sizeof(b1);
  readFromFlash(offset, w2, sizeof(w2));
  offset += sizeof(w2);
  readFromFlash(offset, b2, sizeof(b2));
  return true;
}

// Write w1, b1, w2, b2 into the flash area. Returns true if it worked.
bool saveWeights() {
  mbed::FlashIAP flash;
  if (flash.init() != 0) {
    return false;
  }

  uint32_t base = (uint32_t)(uintptr_t) flashStore;   // address of our flash area
  bool ok = true;

  // we write in 4-byte steps (one float at a time is fine)
  if (flash.get_page_size() > 4) {
    ok = false;
  }

  // 1. erase the whole area (erased flash reads as 0xFF bytes)
  if (ok) {
    ok = (flash.erase(base, STORE_SIZE) == 0);
  }

  // 2. write the weights
  uint32_t offset = 8;
  if (ok) {
    ok = (flash.program(w1, base + offset, sizeof(w1)) == 0);
  }
  offset += sizeof(w1);
  if (ok) {
    ok = (flash.program(b1, base + offset, sizeof(b1)) == 0);
  }
  offset += sizeof(b1);
  if (ok) {
    ok = (flash.program(w2, base + offset, sizeof(w2)) == 0);
  }
  offset += sizeof(w2);
  if (ok) {
    ok = (flash.program(b2, base + offset, sizeof(b2)) == 0);
  }

  // 3. write the header LAST. If the power goes off halfway through
  //    saving, the magic number is missing and the half-saved weights
  //    are never loaded.
  uint32_t header[2] = {SAVE_MAGIC, N_FLOATS};
  if (ok) {
    ok = (flash.program(header, base, 8) == 0);
  }

  flash.deinit();
  return ok;
}