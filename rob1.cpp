// Курсовая: "Ленточный конвейер на предприятии"
// C++ / OpenGL 3.3 core, GLFW + GLEW + GLM. Все текстуры генерируются кодом (внешние файлы не нужны).
//
// Управление:
//   W A S D  - движение камеры, R / F - вверх / вниз, Shift - быстрее
//   Мышь     - поворот камеры, колесо - масштаб (FOV)
//   Пробел   - пуск / остановка ленты
//   + / -    - скорость ленты
//   Z / X    - поворот манипулятора над лентой
//   Вниз / Вверх - опустить / поднять захват манипулятора
//   C        - захватить коробку (захват должен быть над коробкой на ленте)
//   V        - отпустить коробку (бросок: учитывается скорость поворота руки)
//   Esc      - выход

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#pragma comment(lib, "opengl32.lib")

// ---------------------------------------------------------------- шейдеры
static const char* VS = R"(#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
uniform mat4 model, view, proj;
uniform vec2 uvScale, uvOffset;
out vec3 FragPos; out vec3 Normal; out vec2 UV;
void main(){
    vec4 w = model * vec4(aPos, 1.0);
    FragPos = w.xyz;
    Normal = transpose(inverse(mat3(model))) * aNormal;
    UV = aUV * uvScale + uvOffset;
    gl_Position = proj * view * w;
}
)";

static const char* FS = R"(#version 330 core
in vec3 FragPos; in vec3 Normal; in vec2 UV;
out vec4 FragColor;
uniform sampler2D tex;
uniform vec3 viewPos;
uniform vec3 lightPos[3];
uniform vec3 lightColor;
uniform vec3 tint;
uniform float specStrength, shininess, emissive, alpha;
uniform sampler2DArray shadowMaps;   // one shadow map per lamp
uniform mat4 lightSpace[3];

// shadow amount (0 = lit, 1 = full shadow), PCF 3x3
float shadowFactor(int i, vec3 N, vec3 L){
    float ndl = max(dot(N, L), 0.0);
    vec3 p = FragPos + N * (0.02 + 0.05 * (1.0 - ndl));    // normal offset against shadow acne
    vec4 lp = lightSpace[i] * vec4(p, 1.0);
    vec3 pc = lp.xyz / lp.w * 0.5 + 0.5;
    if (pc.z > 1.0 || pc.x < 0.0 || pc.x > 1.0 || pc.y < 0.0 || pc.y > 1.0) return 0.0;
    vec2 texel = 1.0 / vec2(textureSize(shadowMaps, 0).xy);
    float sh = 0.0;
    for (int x = -1; x <= 1; x++)
        for (int y = -1; y <= 1; y++) {
            float d = texture(shadowMaps, vec3(pc.xy + vec2(x, y) * texel, float(i))).r;
            sh += (pc.z - 0.001 > d) ? 1.0 : 0.0;
        }
    return sh / 9.0;
}

void main(){
    vec3 base = texture(tex, UV).rgb * tint;
    if (emissive > 0.5) { FragColor = vec4(tint, alpha); return; }
    vec3 N = normalize(Normal);
    if (!gl_FrontFacing) N = -N;               // double-sided surfaces (glass)
    vec3 V = normalize(viewPos - FragPos);
    vec3 res = 0.22 * lightColor * base;       // ambient light
    for (int i = 0; i < 3; i++) {
        vec3 L = lightPos[i] - FragPos;
        float d = length(L); L /= d;
        float att = 1.0 / (1.0 + 0.09 * d + 0.032 * d * d);
        float diff = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), shininess) * specStrength;
        float sh = shadowFactor(i, N, L);
        res += att * lightColor * (1.0 - sh) * (diff * base + vec3(spec));
    }
    FragColor = vec4(res, alpha);
}
)";

// Шейдеры прохода теней: только глубина с точки зрения лампы
static const char* VS_SHADOW = R"(#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 model, lightSpace;
void main(){ gl_Position = lightSpace * model * vec4(aPos, 1.0); }
)";

static const char* FS_SHADOW = R"(#version 330 core
void main(){}
)";

static GLuint compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048]; glGetShaderInfoLog(s, 2048, nullptr, log);
        std::printf("%s shader compile error:\n%s\n", type == GL_VERTEX_SHADER ? "VERTEX" : "FRAGMENT", log);
    }
    return s;
}

static GLuint makeProgram(const char* vsSrc, const char* fsSrc) {
    GLuint p = glCreateProgram();
    GLuint v = compile(GL_VERTEX_SHADER, vsSrc), f = compile(GL_FRAGMENT_SHADER, fsSrc);
    glAttachShader(p, v); glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { char log[1024]; glGetProgramInfoLog(p, 1024, nullptr, log); std::printf("Link error:\n%s\n", log); }
    glDeleteShader(v); glDeleteShader(f);
    return p;
}

// ---------------------------------------------------------------- меши
struct Mesh { GLuint vao = 0, vbo = 0; GLsizei count = 0; };

static Mesh makeMesh(const std::vector<float>& d) {   // формат вершины: pos(3) normal(3) uv(2)
    Mesh m;
    m.count = (GLsizei)(d.size() / 8);
    glGenVertexArrays(1, &m.vao);
    glGenBuffers(1, &m.vbo);
    glBindVertexArray(m.vao);
    glBindBuffer(GL_ARRAY_BUFFER, m.vbo);
    glBufferData(GL_ARRAY_BUFFER, d.size() * sizeof(float), d.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(3 * sizeof(float)));
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(0); glEnableVertexAttribArray(1); glEnableVertexAttribArray(2);
    glBindVertexArray(0);
    return m;
}

static void pushV(std::vector<float>& d, glm::vec3 p, glm::vec3 n, float u, float v) {
    d.insert(d.end(), { p.x, p.y, p.z, n.x, n.y, n.z, u, v });
}

// Единичный куб [-0.5; 0.5]^3. На каждой грани UV 0..1 (на грани +Y ось u направлена вдоль +X).
static Mesh makeCube() {
    struct Face { glm::vec3 n, u, v; };
    const Face faces[6] = {
        {{ 1,0,0},{0,0,-1},{0,1,0}}, {{-1,0,0},{0,0, 1},{0,1,0}},
        {{0, 1,0},{1,0, 0},{0,0,-1}}, {{0,-1,0},{1,0, 0},{0,0, 1}},
        {{0,0, 1},{1,0, 0},{0,1,0}}, {{0,0,-1},{-1,0,0},{0,1,0}} };
    std::vector<float> d;
    for (const Face& f : faces) {
        glm::vec3 c = f.n * 0.5f;
        glm::vec3 p00 = c - f.u * 0.5f - f.v * 0.5f, p10 = c + f.u * 0.5f - f.v * 0.5f;
        glm::vec3 p11 = c + f.u * 0.5f + f.v * 0.5f, p01 = c - f.u * 0.5f + f.v * 0.5f;
        pushV(d, p00, f.n, 0, 0); pushV(d, p10, f.n, 1, 0); pushV(d, p11, f.n, 1, 1);
        pushV(d, p00, f.n, 0, 0); pushV(d, p11, f.n, 1, 1); pushV(d, p01, f.n, 0, 1);
    }
    return makeMesh(d);
}

// Единичный цилиндр: ось Y, высота 1, диаметр 1, с торцами.
static Mesh makeCylinder(int N = 32) {
    std::vector<float> d;
    const float PI = 3.14159265f;
    for (int i = 0; i < N; i++) {
        float a0 = 2 * PI * i / N, a1 = 2 * PI * (i + 1) / N;
        glm::vec3 n0(std::cos(a0), 0, std::sin(a0)), n1(std::cos(a1), 0, std::sin(a1));
        glm::vec3 b0 = n0 * 0.5f + glm::vec3(0, -0.5f, 0), t0 = n0 * 0.5f + glm::vec3(0, 0.5f, 0);
        glm::vec3 b1 = n1 * 0.5f + glm::vec3(0, -0.5f, 0), t1 = n1 * 0.5f + glm::vec3(0, 0.5f, 0);
        float u0 = (float)i / N, u1 = (float)(i + 1) / N;
        pushV(d, b1, n1, u1, 0); pushV(d, b0, n0, u0, 0); pushV(d, t0, n0, u0, 1);
        pushV(d, b1, n1, u1, 0); pushV(d, t0, n0, u0, 1); pushV(d, t1, n1, u1, 1);
        // верхний торец
        glm::vec3 c(0, 0.5f, 0), up(0, 1, 0);
        pushV(d, c, up, 0.5f, 0.5f);
        pushV(d, t1, up, 0.5f + t1.x, 0.5f + t1.z);
        pushV(d, t0, up, 0.5f + t0.x, 0.5f + t0.z);
        // нижний торец
        glm::vec3 cb(0, -0.5f, 0), dn(0, -1, 0);
        pushV(d, cb, dn, 0.5f, 0.5f);
        pushV(d, b0, dn, 0.5f + b0.x, 0.5f + b0.z);
        pushV(d, b1, dn, 0.5f + b1.x, 0.5f + b1.z);
    }
    return makeMesh(d);
}

// ---------------------------------------------------------------- процедурные текстуры
enum TexType { T_CONCRETE, T_RUBBER, T_METAL, T_CARDBOARD, T_WALL, T_WHITE, T_COUNT };

static GLuint makeTexture(TexType type) {
    const int S = 128;
    std::vector<unsigned char> px(S * S * 3);
    auto noise = [](int amp) { return (std::rand() % (2 * amp + 1)) - amp; };
    auto clampc = [](int v) { return (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v)); };
    std::srand(1234 + (int)type);
    for (int y = 0; y < S; y++) {
        int rowNoise = noise(12);
        for (int x = 0; x < S; x++) {
            int r = 255, g = 255, b = 255;
            switch (type) {
            case T_CONCRETE: {
                int n = 150 + noise(22);
                bool seam = (x % 64 < 2) || (y % 64 < 2);
                if (seam) n -= 45;
                r = g = b = n; break; }
            case T_RUBBER: {
                int n = 48 + noise(8);
                if (x % 32 < 5) n = 105 + noise(8);      // поперечные рёбра ленты
                r = g = b = n; break; }
            case T_METAL: {
                int n = 150 + rowNoise + noise(4);
                r = n - 5; g = n; b = n + 10; break; }
            case T_CARDBOARD: {
                r = 175 + noise(10); g = 132 + noise(10); b = 84 + noise(10);
                if (y > 54 && y < 74) { r += 30; g += 30; b += 30; }   // скотч
                break; }
            case T_WALL: {
                int n = 205 + noise(6);
                if (y % 32 < 2) n -= 40;
                r = n; g = n - 4; b = n - 18; break; }
            case T_WHITE: default: break;
            }
            int i = (y * S + x) * 3;
            px[i] = clampc(r); px[i + 1] = clampc(g); px[i + 2] = clampc(b);
        }
    }
    GLuint t; glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, S, S, 0, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return t;
}

// ---------------------------------------------------------------- состояние
static GLuint prog, progShadow, curProg;
static bool shadowPass = false;                 // true - рисуем только в карты теней
static GLuint shadowTex = 0, shadowFBO = 0;
static const int SHADOW_RES = 2048;
static glm::mat4 lightSpace[3];
static Mesh cube, cyl;
static GLuint tex[T_COUNT];

static glm::vec3 camPos(0.0f, 2.0f, 6.5f);
static float yaw = -90.0f, pitch = -12.0f, fov = 60.0f;
static bool firstMouse = true;
static double lastX = 0, lastY = 0;

static bool  beltOn = true;
static float beltSpeed = 0.6f;     // м/с
static float beltDist = 0.0f;      // пройденный лентой путь
static float armAngle = 0.0f;      // угол манипулятора, градусы

static const glm::vec3 lampPos[3] = { {-3.0f, 3.3f, 0.0f}, {0.0f, 3.3f, 0.0f}, {3.0f, 3.3f, 0.0f} };

// ---------------------------------------------------------------- коробки и захват манипулятора
// BOX-LOGIC-BEGIN
static const glm::vec3 ARM_PIVOT(-1.6f, 1.6f, -0.9f);   // ось поворота руки манипулятора
static const float BELT_TOP = 0.925f;                    // высота верхней поверхности ленты
static const float SPAN = 5.2f;                          // длина участка ленты, на котором едут коробки
static const int   NBOX = 5;

enum BoxState { ON_BELT, HELD, FALLING, ON_FLOOR };
struct Box {
    BoxState state = ON_BELT;
    float phase = 0.0f, h = 0.3f, yaw = 0.0f, timer = 0.0f;
    glm::vec3 pos = glm::vec3(0.0f), vel = glm::vec3(0.0f);
};
static Box boxes[NBOX];
static float gripDrop = 0.0f;     // опускание захвата, м (0 - верхнее положение)
static float armSpeed = 0.0f;     // угловая скорость руки, град/с (нужна для броска)

// положение центра захвата в мировых координатах
static glm::vec3 gripperPos() {
    float a = glm::radians(armAngle);
    return ARM_PIVOT + glm::vec3(std::sin(a), -0.12f - gripDrop, std::cos(a));
}

static int heldBox() {
    for (int i = 0; i < NBOX; i++) if (boxes[i].state == HELD) return i;
    return -1;
}

// с коробкой в захвате её дно не должно уходить ниже ленты
static float maxGripDrop() {
    int hb = heldBox();
    return hb < 0 ? 0.5f : 0.475f - boxes[hb].h;
}

static float wrapPhase(float p) {
    p = std::fmod(p, SPAN);
    return p < 0.0f ? p + SPAN : p;
}

static float beltX(const Box& b) { return -SPAN / 2 + std::fmod(beltDist + b.phase, SPAN); }

static void initBoxes() {
    for (int i = 0; i < NBOX; i++) {
        Box& b = boxes[i];
        b.state = ON_BELT;
        b.phase = i * (SPAN / NBOX);
        b.h = 0.3f + 0.08f * (i % 2);
        b.pos = glm::vec3(beltX(b), BELT_TOP + b.h / 2, 0.0f);
    }
}

// Захват: коробка на ленте должна быть под захватом (по горизонтали не дальше 0,3 м, по высоте - почти вплотную)
static void grabBox() {
    if (heldBox() >= 0) return;
    glm::vec3 g = gripperPos();
    float gripBottom = g.y - 0.08f;
    int best = -1; float bestD = 1e9f;
    for (int i = 0; i < NBOX; i++) {
        const Box& b = boxes[i];
        if (b.state != ON_BELT) continue;
        float dx = b.pos.x - g.x, dz = b.pos.z - g.z;
        float d = std::sqrt(dx * dx + dz * dz);
        float top = b.pos.y + b.h / 2;
        if (d <= 0.3f && std::fabs(gripBottom - top) <= 0.1f && d < bestD) { best = i; bestD = d; }
    }
    if (best < 0) return;
    float top = boxes[best].pos.y + boxes[best].h / 2;
    boxes[best].state = HELD;
    gripDrop = std::fmax(0.0f, (ARM_PIVOT.y - 0.12f - 0.08f) - top);   // захват смыкается на крышке коробки
}

// Бросок: коробка получает скорость точки на конце руки (касательную к дуге поворота)
static void releaseBox() {
    int hb = heldBox();
    if (hb < 0) return;
    Box& b = boxes[hb];
    float a = glm::radians(armAngle), w = glm::radians(armSpeed);
    const float THROW = 2.0f;                       // усиление броска
    b.vel = glm::vec3(std::cos(a) * w * THROW, 0.0f, -std::sin(a) * w * THROW);
    b.state = FALLING;
}

// в начале ленты должно быть свободное место для возвращаемой коробки
static bool startFree() {
    for (int i = 0; i < NBOX; i++)
        if (boxes[i].state == ON_BELT && boxes[i].pos.x + SPAN / 2 < 0.6f) return false;
    return true;
}

static void updateBoxes(float dt) {
    glm::vec3 grip = gripperPos();
    for (int i = 0; i < NBOX; i++) {
        Box& b = boxes[i];
        switch (b.state) {
        case ON_BELT:
            b.pos = glm::vec3(beltX(b), BELT_TOP + b.h / 2, 0.0f);
            b.yaw = 0.0f;
            break;
        case HELD:
            b.pos = glm::vec3(grip.x, grip.y - 0.08f - b.h / 2, grip.z);
            b.yaw = armAngle;
            break;
        case FALLING: {
            b.vel.y -= 9.81f * dt;
            float prevY = b.pos.y;
            b.pos += b.vel * dt;
            b.pos.x = std::fmax(-9.8f, std::fmin(9.8f, b.pos.x));
            b.pos.z = std::fmax(-5.8f, std::fmin(5.8f, b.pos.z));
            float az = std::fabs(b.pos.z);
            // коробка, упавшая на боковую направляющую рамы, соскальзывает с неё
            if (std::fabs(b.pos.x) <= 3.15f && az > 0.3f && az < 0.62f && b.pos.y - b.h / 2 > 0.02f)
                b.pos.z += (b.pos.z >= 0.0f ? 1.0f : -1.0f) * 0.8f * dt;
            bool onTop = std::fabs(b.pos.x) < 2.59f && az <= 0.3f && prevY >= BELT_TOP + b.h / 2 - 0.02f;
            float level = onTop ? BELT_TOP + b.h / 2 : b.h / 2;
            if (b.pos.y <= level) {
                if (onTop) {                                   // коробка упала на ленту и поехала дальше
                    b.state = ON_BELT;
                    b.phase = wrapPhase(b.pos.x + SPAN / 2 - beltDist);
                    b.vel = glm::vec3(0.0f);
                    b.yaw = 0.0f;
                    b.pos = glm::vec3(beltX(b), level, 0.0f);
                }
                else {                                       // пол: небольшой отскок, затем покой
                    b.pos.y = level;
                    if (b.vel.y < -1.5f) { b.vel.y = -b.vel.y * 0.3f; b.vel.x *= 0.5f; b.vel.z *= 0.5f; }
                    else { b.vel = glm::vec3(0.0f); b.state = ON_FLOOR; b.timer = 0.0f; }
                }
            }
            break; }
        case ON_FLOOR:
            b.timer += dt;
            if (b.timer > 4.0f && startFree()) {               // через 4 с коробка возвращается в начало ленты
                b.state = ON_BELT;
                b.phase = wrapPhase(-beltDist);
                b.yaw = 0.0f;
                b.pos = glm::vec3(beltX(b), BELT_TOP + b.h / 2, 0.0f);
            }
            break;
        }
    }
}
// BOX-LOGIC-END

// ---------------------------------------------------------------- отрисовка
struct Mat {
    TexType t = T_WHITE;
    glm::vec3 tint = glm::vec3(1.0f);
    glm::vec2 uvScale = glm::vec2(1.0f), uvOffset = glm::vec2(0.0f);
    float spec = 0.2f, shin = 32.0f, emissive = 0.0f, alpha = 1.0f;
};

static void draw(const Mesh& m, const glm::mat4& model, const Mat& mt) {
    glUniformMatrix4fv(glGetUniformLocation(curProg, "model"), 1, GL_FALSE, glm::value_ptr(model));
    if (shadowPass) {                       // в карту теней пишем только геометрию
        glBindVertexArray(m.vao);
        glDrawArrays(GL_TRIANGLES, 0, m.count);
        return;
    }
    glUniform3fv(glGetUniformLocation(prog, "tint"), 1, glm::value_ptr(mt.tint));
    glUniform2fv(glGetUniformLocation(prog, "uvScale"), 1, glm::value_ptr(mt.uvScale));
    glUniform2fv(glGetUniformLocation(prog, "uvOffset"), 1, glm::value_ptr(mt.uvOffset));
    glUniform1f(glGetUniformLocation(prog, "specStrength"), mt.spec);
    glUniform1f(glGetUniformLocation(prog, "shininess"), mt.shin);
    glUniform1f(glGetUniformLocation(prog, "emissive"), mt.emissive);
    glUniform1f(glGetUniformLocation(prog, "alpha"), mt.alpha);
    glBindTexture(GL_TEXTURE_2D, tex[mt.t]);
    glBindVertexArray(m.vao);
    glDrawArrays(GL_TRIANGLES, 0, m.count);
}

static glm::mat4 TRS(glm::vec3 pos, glm::vec3 scale) {
    return glm::scale(glm::translate(glm::mat4(1.0f), pos), scale);
}

// Цех: пол, стены, потолок
static void drawRoom() {
    if (shadowPass) return;     // стены и пол только принимают тени
    Mat floor; floor.t = T_CONCRETE; floor.uvScale = { 10, 6 }; floor.spec = 0.35f; floor.shin = 64;
    draw(cube, TRS({ 0, -0.05f, 0 }, { 20, 0.1f, 12 }), floor);

    Mat wall; wall.t = T_WALL; wall.uvScale = { 6, 2 }; wall.spec = 0.05f;
    draw(cube, TRS({ 0, 2.5f, -6.1f }, { 20, 5, 0.2f }), wall);
    draw(cube, TRS({ -10.1f, 2.5f, 0 }, { 0.2f, 5, 12 }), wall);
    draw(cube, TRS({ 10.1f, 2.5f, 0 }, { 0.2f, 5, 12 }), wall);

    Mat ceil; ceil.t = T_METAL; ceil.uvScale = { 8, 4 }; ceil.tint = glm::vec3(0.6f); ceil.spec = 0.1f;
    draw(cube, TRS({ 0, 5.05f, 0 }, { 20, 0.1f, 12 }), ceil);
}

// Подвесные лампы (составной объект: шнур + плафон)
static void drawLamps() {
    if (shadowPass) return;
    Mat cord; cord.t = T_METAL; cord.tint = glm::vec3(0.2f); cord.spec = 0.1f;
    Mat shade; shade.emissive = 1.0f; shade.tint = glm::vec3(1.0f, 0.95f, 0.8f);
    Mat cap; cap.t = T_METAL; cap.spec = 0.6f;
    for (int i = 0; i < 3; i++) {
        glm::vec3 p = lampPos[i];
        draw(cyl, TRS({ p.x, 4.2f, p.z }, { 0.04f, 1.8f, 0.04f }), cord);
        draw(cube, TRS({ p.x, p.y + 0.1f, p.z }, { 0.6f, 0.2f, 0.6f }), cap);       // корпус
        draw(cube, TRS({ p.x, p.y + 0.005f, p.z }, { 0.5f, 0.02f, 0.5f }), shade);  // светящаяся панель
    }
}

// Конвейер (составной объект): рама, опоры, ролики, лента, двигатель
static void drawConveyor() {
    const float L = 6.0f, W = 0.8f, beltY = 0.9f;

    Mat metal; metal.t = T_METAL; metal.spec = 0.7f; metal.shin = 64; metal.tint = glm::vec3(0.55f, 0.65f, 0.8f);
    Mat dark;  dark.t = T_METAL;  dark.spec = 0.5f;  dark.tint = glm::vec3(0.25f);

    // боковые направляющие и опоры
    for (int s = -1; s <= 1; s += 2) {
        draw(cube, TRS({ 0, 0.78f, s * (W / 2 + 0.05f) }, { L + 0.2f, 0.16f, 0.08f }), metal);
        for (int k = -1; k <= 1; k += 2)
            draw(cube, TRS({ k * 2.8f, 0.38f, s * (W / 2 + 0.05f) }, { 0.1f, 0.76f, 0.1f }), metal);
        // поперечина между опорами
    }
    for (int k = -1; k <= 1; k += 2)
        draw(cube, TRS({ k * 2.8f, 0.2f, 0 }, { 0.08f, 0.08f, W + 0.1f }), metal);

    // лента: текстура "ползёт" вдоль оси X
    Mat belt; belt.t = T_RUBBER; belt.spec = 0.1f; belt.shin = 8;
    belt.uvScale = { 20.0f, 1.0f };
    belt.uvOffset = { -std::fmod(beltDist / 0.3f, 1.0f) * 1.0f, 0.0f };   // шаг ребра 0.3 м
    draw(cube, TRS({ 0, beltY, 0 }, { L, 0.05f, W }), belt);

    // барабаны на концах ленты (вращаются)
    const float R = 0.1f;
    float spin = glm::degrees(beltDist / R);
    Mat drum; drum.t = T_RUBBER; drum.uvScale = { 4.0f, 1.0f }; drum.spec = 0.3f; drum.tint = glm::vec3(1.4f);
    for (int k = -1; k <= 1; k += 2) {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(k * L / 2, beltY - 0.025f - R, 0));
        m = glm::rotate(m, glm::radians(90.0f), glm::vec3(1, 0, 0));          // ось Y -> ось Z
        m = glm::rotate(m, glm::radians(-spin), glm::vec3(0, 1, 0));          // вращение вокруг оси
        m = glm::scale(m, glm::vec3(2 * R, W + 0.1f, 2 * R));
        draw(cyl, m, drum);
    }

    // промежуточные ролики под лентой (неподвижные опоры)
    for (int i = -2; i <= 2; i++)
        draw(cube, TRS({ i * 1.0f, 0.82f, 0 }, { 0.06f, 0.06f, W }), dark);

    // двигатель с маховиком (составной узел)
    draw(cube, TRS({ 3.55f, 0.45f, 0 }, { 0.5f, 0.5f, 0.55f }), dark);
    glm::mat4 fw = glm::translate(glm::mat4(1.0f), glm::vec3(3.9f, 0.45f, 0));
    fw = glm::rotate(fw, glm::radians(90.0f), glm::vec3(0, 0, 1));            // ось Y -> ось X
    fw = glm::rotate(fw, glm::radians(-spin * 0.6f), glm::vec3(0, 1, 0));
    fw = glm::scale(fw, glm::vec3(0.4f, 0.12f, 0.4f));
    Mat fly; fly.t = T_RUBBER; fly.uvScale = { 3.0f, 1.0f }; fly.tint = glm::vec3(1.6f, 0.9f, 0.7f); fly.spec = 0.4f;
    draw(cyl, fw, fly);
}

// Коробки (на ленте, в захвате манипулятора, в полёте и на полу)
static void drawBoxes() {
    Mat box; box.t = T_CARDBOARD; box.spec = 0.05f;
    for (int i = 0; i < NBOX; i++) {
        const Box& b = boxes[i];
        glm::mat4 m = glm::translate(glm::mat4(1.0f), b.pos);
        m = glm::rotate(m, glm::radians(b.yaw), glm::vec3(0, 1, 0));
        m = glm::scale(m, glm::vec3(0.42f, b.h, 0.42f));
        draw(cube, m, box);
    }
}

// Поворотный манипулятор (составной объект): Z / X - поворот, Вверх / Вниз - захват, C / V - взять / отпустить
static void drawArm() {
    Mat metal; metal.t = T_METAL; metal.spec = 0.6f; metal.tint = glm::vec3(0.9f, 0.6f, 0.2f);
    glm::vec3 pivot = ARM_PIVOT;
    draw(cube, TRS({ -1.6f, 0.05f, -0.9f }, { 0.4f, 0.1f, 0.4f }), metal);           // основание
    draw(cyl, TRS({ pivot.x, 0.85f, pivot.z }, { 0.12f, 1.5f, 0.12f }), metal);       // стойка
    glm::mat4 a = glm::translate(glm::mat4(1.0f), pivot);
    a = glm::rotate(a, glm::radians(armAngle), glm::vec3(0, 1, 0));
    draw(cube, glm::scale(glm::translate(a, glm::vec3(0, 0, 0.5f)), glm::vec3(0.1f, 0.1f, 1.0f)), metal);   // рука
    // штанга и захват опускаются на gripDrop; пока коробка в захвате, захват подсвечен красным
    Mat rod = metal; rod.tint = glm::vec3(0.3f);
    draw(cube, glm::scale(glm::translate(a, glm::vec3(0, -0.04f - gripDrop / 2, 1.0f)), glm::vec3(0.03f, gripDrop + 0.02f, 0.03f)), rod);
    Mat grip = metal;
    if (heldBox() >= 0) grip.tint = glm::vec3(1.0f, 0.35f, 0.25f);
    draw(cube, glm::scale(glm::translate(a, glm::vec3(0, -0.12f - gripDrop, 1.0f)), glm::vec3(0.16f, 0.16f, 0.16f)), grip); // захват
}

// Прозрачный защитный кожух над лентой (рисуется последним)
static void drawGlassGuard() {
    if (shadowPass) return;
    Mat glass; glass.alpha = 0.25f; glass.tint = glm::vec3(0.6f, 0.85f, 1.0f); glass.spec = 1.0f; glass.shin = 128;
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_FALSE);
    draw(cube, TRS({ 1.2f, 1.3f, 0 }, { 1.4f, 0.8f, 1.0f }), glass);
    glDepthMask(GL_TRUE);
    glEnable(GL_CULL_FACE);
}

// ---------------------------------------------------------------- ввод
static void keyCb(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, GLFW_TRUE);
    if (key == GLFW_KEY_SPACE) beltOn = !beltOn;
    if (key == GLFW_KEY_C) grabBox();
    if (key == GLFW_KEY_V) releaseBox();
    if (key == GLFW_KEY_EQUAL || key == GLFW_KEY_KP_ADD)       beltSpeed = std::fmin(beltSpeed + 0.15f, 2.0f);
    if (key == GLFW_KEY_MINUS || key == GLFW_KEY_KP_SUBTRACT)  beltSpeed = std::fmax(beltSpeed - 0.15f, 0.0f);
}

static void mouseCb(GLFWwindow*, double x, double y) {
    if (firstMouse) { lastX = x; lastY = y; firstMouse = false; }
    float dx = (float)(x - lastX), dy = (float)(lastY - y);
    lastX = x; lastY = y;
    yaw += dx * 0.1f;
    pitch += dy * 0.1f;
    if (pitch > 89.0f) pitch = 89.0f;
    if (pitch < -89.0f) pitch = -89.0f;
}

static void scrollCb(GLFWwindow*, double, double dy) {
    fov -= (float)dy * 2.0f;
    if (fov < 20.0f) fov = 20.0f;
    if (fov > 90.0f) fov = 90.0f;
}

static glm::vec3 camFront() {
    float cy = std::cos(glm::radians(yaw)), sy = std::sin(glm::radians(yaw));
    float cp = std::cos(glm::radians(pitch)), sp = std::sin(glm::radians(pitch));
    return glm::normalize(glm::vec3(cy * cp, sp, sy * cp));
}

static void processInput(GLFWwindow* w, float dt) {
    glm::vec3 front = camFront();
    glm::vec3 right = glm::normalize(glm::cross(front, glm::vec3(0, 1, 0)));
    float v = 3.0f * dt * (glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ? 2.5f : 1.0f);
    if (glfwGetKey(w, GLFW_KEY_W) == GLFW_PRESS) camPos += front * v;
    if (glfwGetKey(w, GLFW_KEY_S) == GLFW_PRESS) camPos -= front * v;
    if (glfwGetKey(w, GLFW_KEY_D) == GLFW_PRESS) camPos += right * v;
    if (glfwGetKey(w, GLFW_KEY_A) == GLFW_PRESS) camPos -= right * v;
    if (glfwGetKey(w, GLFW_KEY_R) == GLFW_PRESS) camPos.y += v;
    if (glfwGetKey(w, GLFW_KEY_F) == GLFW_PRESS) camPos.y -= v;
    if (glfwGetKey(w, GLFW_KEY_Z) == GLFW_PRESS) armAngle += 60.0f * dt;
    if (glfwGetKey(w, GLFW_KEY_X) == GLFW_PRESS) armAngle -= 60.0f * dt;
    if (armAngle > 70.0f) armAngle = 70.0f;
    if (armAngle < -70.0f) armAngle = -70.0f;
    if (glfwGetKey(w, GLFW_KEY_DOWN) == GLFW_PRESS) gripDrop += 0.5f * dt;
    if (glfwGetKey(w, GLFW_KEY_UP) == GLFW_PRESS)   gripDrop -= 0.5f * dt;
    float maxDrop = maxGripDrop();
    if (gripDrop > maxDrop) gripDrop = maxDrop;
    if (gripDrop < 0.0f) gripDrop = 0.0f;
}

// ---------------------------------------------------------------- main
int main() {
    if (!glfwInit()) return -1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    const int W = 1280, H = 720;
    GLFWwindow* win = glfwCreateWindow(W, H, "Ленточный конвейер на предприятии", nullptr, nullptr);
    if (!win) { glfwTerminate(); return -1; }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);
    glfwSetKeyCallback(win, keyCb);
    glfwSetCursorPosCallback(win, mouseCb);
    glfwSetScrollCallback(win, scrollCb);
    glfwSetInputMode(win, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) { std::printf("GLEW init failed\n"); return -1; }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glEnable(GL_MULTISAMPLE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    prog = makeProgram(VS, FS);
    progShadow = makeProgram(VS_SHADOW, FS_SHADOW);
    curProg = prog;

    // массив из 3 карт теней (по одной на лампу) и framebuffer для рендера в них
    glGenTextures(1, &shadowTex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, shadowTex);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_DEPTH_COMPONENT24, SHADOW_RES, SHADOW_RES, 3, 0,
        GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const float border[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    glTexParameterfv(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_BORDER_COLOR, border);
    glGenFramebuffers(1, &shadowFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, shadowFBO);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, shadowTex, 0, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    cube = makeCube();
    cyl = makeCylinder();
    for (int i = 0; i < T_COUNT; i++) tex[i] = makeTexture((TexType)i);

    initBoxes();
    double prev = glfwGetTime();
    while (!glfwWindowShouldClose(win)) {
        double now = glfwGetTime();
        float dt = (float)(now - prev); prev = now;
        glfwPollEvents();
        float armBefore = armAngle;
        processInput(win, dt);
        armSpeed = dt > 0.0f ? (armAngle - armBefore) / dt : 0.0f;
        if (beltOn) beltDist += beltSpeed * dt;
        updateBoxes(dt);

        // ---- проход теней: сцена рисуется "глазами" каждой лампы (вид вниз)
        glm::mat4 lproj = glm::perspective(glm::radians(120.0f), 1.0f, 0.5f, 15.0f);
        for (int i = 0; i < 3; i++)
            lightSpace[i] = lproj * glm::lookAt(lampPos[i], lampPos[i] + glm::vec3(0, -1, 0), glm::vec3(0, 0, 1));
        glBindFramebuffer(GL_FRAMEBUFFER, shadowFBO);
        glViewport(0, 0, SHADOW_RES, SHADOW_RES);
        glUseProgram(progShadow);
        curProg = progShadow; shadowPass = true;
        for (int i = 0; i < 3; i++) {
            glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, shadowTex, 0, i);
            glClear(GL_DEPTH_BUFFER_BIT);
            glUniformMatrix4fv(glGetUniformLocation(progShadow, "lightSpace"), 1, GL_FALSE, glm::value_ptr(lightSpace[i]));
            drawConveyor();     // отбрасывают тень конвейер, коробки и манипулятор
            drawBoxes();
            drawArm();
        }
        shadowPass = false; curProg = prog;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        int fbw, fbh; glfwGetFramebufferSize(win, &fbw, &fbh);
        if (fbh == 0) continue;
        glViewport(0, 0, fbw, fbh);
        glClearColor(0.08f, 0.09f, 0.11f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glUseProgram(prog);
        glm::mat4 view = glm::lookAt(camPos, camPos + camFront(), glm::vec3(0, 1, 0));
        glm::mat4 proj = glm::perspective(glm::radians(fov), (float)fbw / fbh, 0.1f, 100.0f);
        glUniformMatrix4fv(glGetUniformLocation(prog, "view"), 1, GL_FALSE, glm::value_ptr(view));
        glUniformMatrix4fv(glGetUniformLocation(prog, "proj"), 1, GL_FALSE, glm::value_ptr(proj));
        glUniform3fv(glGetUniformLocation(prog, "viewPos"), 1, glm::value_ptr(camPos));
        glUniform3fv(glGetUniformLocation(prog, "lightPos"), 3, glm::value_ptr(lampPos[0]));
        glUniform3f(glGetUniformLocation(prog, "lightColor"), 1.0f, 0.95f, 0.85f);
        glUniform1i(glGetUniformLocation(prog, "tex"), 0);
        glUniform1i(glGetUniformLocation(prog, "shadowMaps"), 1);
        glUniformMatrix4fv(glGetUniformLocation(prog, "lightSpace"), 3, GL_FALSE, glm::value_ptr(lightSpace[0]));
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D_ARRAY, shadowTex);
        glActiveTexture(GL_TEXTURE0);

        drawRoom();
        drawLamps();
        drawConveyor();
        drawBoxes();
        drawArm();
        drawGlassGuard();      // прозрачные объекты - в конце

        char title[160];
        std::snprintf(title, sizeof(title), "Ленточный конвейер | лента: %s, %.2f м/с | захват: %s, опущен на %.2f м",
            beltOn ? "работает" : "остановлена", beltSpeed,
            heldBox() >= 0 ? "держит коробку" : "свободен", gripDrop);
        glfwSetWindowTitle(win, title);
        glfwSwapBuffers(win);
    }
    glfwTerminate();
    return 0;
}
