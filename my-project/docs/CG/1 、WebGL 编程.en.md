[TOC]

---

## I. OpenGL, WebGL, Three.js

How would you draw a red cube on a web page?

- Start by locating the cube’s eight vertices.
- Split each face into two triangles. That gives you **12 triangles** across the six faces.
- Place the cube in the scene, set its color, and choose a viewpoint.

| Name | Meaning |
|---|---|
| OpenGL | A cross-platform graphics API |
| WebGL | A graphics API for web browsers |
| Three.js | A JavaScript library that wraps low-level 3D graphics operations |
| GLSL | The language used to write shaders |
| GLUT | A toolkit for window management, keyboard and mouse input, and related tasks |
| GPU | A processor that runs many graphics operations in parallel |

!!! question "Why use Three.js if we already have WebGL?"

    Suppose we want a sphere instead of a cube. In Three.js, we can just swap out the geometry. The library works out where the vertices go and which ones form each triangle.

---

## II. Setting Up a Three.js Scene

Let’s keep working with the same cube.

| Object | Three.js Class | Role |
|---|---|---|
| Scene | Scene | The studio |
| Camera | Camera | The viewpoint |
| Renderer | Renderer | Draws the scene as the camera sees it |
| Geometry | Geometry | The shape of the object |
| Material | Material | How the surface looks |
| Mesh | Mesh | An object in the scene |
| Light | Light | How the object is lit |
| Controls | Controls | How you move the camera and interact |

Geometry defines **the shape**. The material determines **how the surface looks**. Put them together and you get an object in the scene.

\[ \boxed{\text{Mesh}=\text{Geometry}+\text{Material}} \]

!!! example "Draw a cube."

    ```javascript
    const scene = new THREE.Scene();

    const camera = new THREE.PerspectiveCamera(
        75, width / height, 0.1, 1000
    );

    const renderer = new THREE.WebGLRenderer();

    const geometry = new THREE.BoxGeometry(1, 1, 1);

    const material = new THREE.MeshBasicMaterial({
        color: 0xff0000
    });

    const cube = new THREE.Mesh(geometry, material);

    scene.add(cube);

    camera.position.z = 5;

    renderer.render(scene, camera);
    ```

    There are two areas that need attention here.

    - By default, the cube is located at the origin, and the camera is also at the origin. Now, move the **camera** to position 5 along the z-axis. If we look in the direction of the negative z-axis, the cube will appear in front of the camera.
    - There is no light source added to the entire section of code. Why is the cube still red? This is because **MeshBasicMaterial** is used here, and it isn’t affected by lighting effects.

    The settings for the canvas are omitted here. If we want to display it on a web page, we need to take care of those settings before rendering.

    ```javascript
    renderer.setSize(width, height);
    document.body.appendChild(renderer.domElement);
    ```

**Four parameters of the perspective camera**

```javascript
new THREE.PerspectiveCamera(fov, aspect, near, far)
```

| Parameters | Meaning |
|---|---|
| fov | Vertical field of view angle |
| aspect | Aspect ratio |
| near | Distance to the Near Clipping Plane |
| far | Distance to the Far Clipping Plane |

The larger the field of view, the wider the range that can be seen, provided the position of the camera remains unchanged. As a result, objects appear to be smaller.

---

## III. OpenGL rendering pipeline

We split the cube into 12 triangles. Pick one. We only specified three vertices, so **where do the colors of all those pixels inside the triangle come from?**

```mermaid
flowchart TD
    A["Vertex Input"] --> B["Vertex Shader"]
    B --> C["Primitive Assembly"]
    C --> D["Clipping"]
    D --> E["Perspective Division and Viewport Transformation"]
    E --> F["Rasterization and Interpolation"]
    F --> G["Fragment Shader"]
    G --> H["Depth Testing and Blending"]
    H --> I["Framebuffer"]
```

### 1. Vertex Input

A triangle has three vertices.

Each vertex can carry:

| Data | Meaning |
|---|---|
| Position | Vertex position |
| Color | Vertex color |
| Normal | Normal vector, used for lighting calculations |
| UV | Texture coordinates, indicating the specific position on the image |

### 2. Vertex Shader

Every vertex needs to be processed by the vertex shader. Its main task is to **calculate the position of the vertex after the transformation**.

```glsl
gl_Position = projection * view * model * position;
```

\[ \boxed{P_{clip}=PVM P_{local}} \]

| matrix | Full name | Purpose |
|---|---|---|
| M | Model | Put the object into the world |
| V | View | Switch to camera observation coordinate system |
| P | Projection | Perform projection transformation |

**The output of `gl_Position` is in homogeneous cropping coordinates.**

In order to obtain the correct screen position, it is necessary to go through perspective division and viewport transformation steps.

### 3. Primitive Assembly

The vertex shader processes each individual vertex.

The element assembly is responsible for organizing these elements into basic elements such as points, line segments, triangles, etc., according to the specified methods.

| Drawing mode | Meaning |
|---|---|
| POINTS | Independent points |
| LINES | Each pair of vertices forms a line segment. |
| LINE_STRIP | continuous break line |
| LINE_LOOP | Closure line |
| TRIANGLES | Every three vertices form a triangle. |
| TRIANGLE_STRIP | Triangle belt |
| TRIANGLE_FAN | Triangle fan |

If there are \(n\) vertices, when indexing is not used and \(n\geq3\):

| Mode | Number of elements |
|---|---|
| LINES | \(\lfloor n/2\rfloor\) |
| LINE_STRIP | \(n-1\) |
| LINE_LOOP | \(n\) |
| TRIANGLES | \(\lfloor n/3\rfloor\) |
| TRIANGLE_STRIP | \(n-2\) |
| TRIANGLE_FAN | \(n-2\) |

### 4. Clipping

Remove the parts that are outside the observation range.

For example, if a triangle has half of its area outside the screen, then we need to calculate the intersection point with the clipping boundary, and only keep the part that is within the visible range.

### 5. Perspective Division and Viewport Transformation

Assume that after the clipping process, there is a point \((2,1,0,4)\). The first three numbers are divided by the last number, resulting in \((0.5,0.25,0)\). Only then does the process enter the **normalization of the device coordinate system**. Then, based on the position and size of the viewport, it is determined where this point will be drawn on the screen.

### 6. Rasterization

The computer now knows the three vertices. Which pixels does the triangle cover? Rasterization answers that question and produces fragments. We also need a color and UV coordinates at each position inside the triangle. Computing those attributes is called **interpolation**.

### 7. Fragment Shader

The main task of a fragment shader is to calculate the output color of each fragment.

```glsl
fragColor = texture(uTexture, vUV);
```

It refers to sampling colors from the specified texture, using the UV coordinates obtained through interpolation.

### 8. Depth Testing and Blending

Suppose there are two objects at the same position on the screen.

One is close to you, the other is far away from you. So, which one should be displayed?

For normal, opaque objects, it’s possible to retain closer pixels through depth testing.

The mixing operation can be used to handle translucent effects.

---

## IV. Shader variables

| Variable | Meaning |
|---|---|
| attribute | In the old format, the attributes input for each vertex |
| uniform | Data provided uniformly by the program during the drawing process |
| varying | In the old version, it refers to the data that is passed and interpolated between the vertex and fragment shader. |
| in | New version of GLSL input interface |
| out | New version of GLSL output format |
| gl_Position | Clip-space position output by the vertex shader |
| gl_FragColor | Pixel color output in the old version of GLSL |
| sampler2D | 2D texture sampler types |

!!! question "When the cube rotates, which data are shared among different elements?"

    - The position of each vertex is different, so the position belongs to the vertex attributes.
    - The entire cube rotates at the same angle this time; therefore, the angle can be described as “uniform”.
    - To achieve continuous color changes within the triangle, the colors of the vertices need to be interpolated and passed to the fragment shader.

---

## V. Common OpenGL functions

| Functions | Purpose |
|---|---|
| `glClearColor()` | Set the clearing color for the color buffer. |
| `glClear()` | Actually performing buffer clearance operations |
| `glViewport()` | Set the viewport settings |
| `glEnable()` | Enable the specified function |
| `glDisable()` | Disable the specified function |
| `glDrawArrays()` | Rendering based on the vertex array |
| `glDrawElements()` | Rendered based on the index |
| `glBegin()` | Traditional OpenGL began to define the primitives used in graphics rendering. |
| `glEnd()` | Traditional OpenGL ends the definition of graphic elements. |
| `glVertex()` | Traditional OpenGL specifies vertices. |
| `glutDisplayFunc()` | Registration Display Callback Function |
| `glutKeyboardFunc()` | Registration keyboard callback function |
| `glutMainLoop()` | Entering the event loop |

!!! question "What if I only write the first line below? Will the screen turn red?"

    ```cpp
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    ```

    The first line sets the color to red, and only in the second line is the color buffer actually cleared to red.

---

## VI. Window to Viewport Transformation

!!! question "What are a window and a viewport?"

    - <u> window, Window</u>: Which section would you like to view?
    - <u>Viewport</u> determines where to draw this region and how large it should be.

    Suppose we zoom in on a map. If a city was originally located at the 30% horizontal position, it should still be at the 30% horizontal position after zooming in.

    Therefore, what remains unchanged before and after the transformation is the **relative position** of the points within this region.

Window range: \([w_1,w_2]\times[w_3,w_4]\)

Viewport range: \([v_1,v_2]\times[v_3,v_4]\)

\[ \boxed{x_v=v_1+ \frac{x_w-w_1}{w_2-w_1}(v_2-v_1)} \]

\[ \boxed{y_v=v_3+ \frac{y_w-w_3}{w_4-w_3}(v_4-v_3)} \]

!!! example "Please map the points in the window to the coordinates in the viewport."

    \[ w_1=10,\quad w_2=20,\quad w_3=40,\quad w_4=80 \]

    \[ v_1=80,\quad v_2=110,\quad v_3=10,\quad v_4=130 \]

    A point \(P=(15,60)\) in the window

    Please obtain the coordinates after the mapping.

    Calculate the horizontal proportion.

    \[ \frac{15-10}{20-10}=\frac12 \]

    Calculate the vertical proportion.

    \[ \frac{60-40}{80-40}=\frac12 \]

    Map to the new region.

    \[ x_v=80+\frac12(110-80)=95 \]

    \[ y_v=10+\frac12(130-10)=70 \]

    \[ \boxed{P'=(95,70)} \]

    It can also be seen here that the original point is exactly in the middle of the window. Therefore, after the transformation, the new point should also be in the middle of the viewport. The abscissa is taken as the average of 80 and 110, and the ordinate is taken as the average of 10 and 130. The result is **(95,70)**.

---

## VII. Texture mapping

Suppose we now want to paste an image onto a triangle.

!!! question "What does a vertex shader do?"

    Each vertex has its own position, texture coordinates, and can also have color and normal vectors. The three vertices share the same model, observation, and projection matrices. The vertex shader calculates the **homogeneous clipping coordinates** and stores them in `gl_Position`, while also passing the texture coordinates along with them.

!!! question "Where do the texture coordinates in the middle of the triangle come from?"

    Assuming the \(w\) values for the three vertices are the same, the texture coordinates are as follows:

    | Vertex | u | v |
    |---|---|---|
    | A | 0 | 0 |
    | B | 1 | 0 |
    | C | 0 | 1 |

    So, what position on the image corresponds to the midpoint of AB?

    \[ \frac{(0,0)+(1,0)}2=(0.5,0) \]

    Therefore, all that is needed is to provide the UV coordinates of the three vertices. During rasterization, the UV coordinates of all the individual pixels can be determined through **interpolation**. In actual perspective projection calculations, the \(w\) values for the three vertices may differ. By default, **perspective correction interpolation** is performed. The pixel shader then uses these UV coordinates to retrieve the colors from the image.

!!! question "Why can aliasing still occur with bilinear filtering?"

    Assume that there is an image of \(1024\times1024\), which is currently displayed in the area of \(64\times64\).

    \[ \frac{1024}{64}=16 \]

    Each screen pixel covers **256 texels** in the original image. Bilinear filtering samples only **four neighboring texels**. A small camera movement can pick a different set of four, causing the image to flicker.

    A <u>mipmap</u> stores prefiltered copies of the texture at successively smaller resolutions. Here we can sample the \(64\times64\) level directly.
