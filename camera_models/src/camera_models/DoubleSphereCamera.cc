#include "camodocal/camera_models/DoubleSphereCamera.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgproc/imgproc.hpp>

namespace camodocal
{

// ============================================================
// Parameters
// ============================================================

DoubleSphereCamera::Parameters::Parameters()
    : Camera::Parameters(Camera::DOUBLE_SPHERE)
    , m_alpha(0.0)
    , m_xi(0.0)
    , m_fx(0.0)
    , m_fy(0.0)
    , m_cx(0.0)
    , m_cy(0.0)
{
}

DoubleSphereCamera::Parameters::Parameters(
    const std::string& cameraName,
    int w, int h,
    double alpha, double xi,
    double fx, double fy,
    double cx, double cy)
    : Camera::Parameters(Camera::DOUBLE_SPHERE, cameraName, w, h)
    , m_alpha(alpha)
    , m_xi(xi)
    , m_fx(fx)
    , m_fy(fy)
    , m_cx(cx)
    , m_cy(cy)
{
}

double& DoubleSphereCamera::Parameters::alpha(void) { return m_alpha; }
double& DoubleSphereCamera::Parameters::xi(void) { return m_xi; }
double& DoubleSphereCamera::Parameters::fx(void) { return m_fx; }
double& DoubleSphereCamera::Parameters::fy(void) { return m_fy; }
double& DoubleSphereCamera::Parameters::cx(void) { return m_cx; }
double& DoubleSphereCamera::Parameters::cy(void) { return m_cy; }

double DoubleSphereCamera::Parameters::alpha(void) const { return m_alpha; }
double DoubleSphereCamera::Parameters::xi(void) const { return m_xi; }
double DoubleSphereCamera::Parameters::fx(void) const { return m_fx; }
double DoubleSphereCamera::Parameters::fy(void) const { return m_fy; }
double DoubleSphereCamera::Parameters::cx(void) const { return m_cx; }
double DoubleSphereCamera::Parameters::cy(void) const { return m_cy; }

bool
DoubleSphereCamera::Parameters::readFromYamlFile(const std::string& filename)
{
    cv::FileStorage fs(filename, cv::FileStorage::READ);

    if (!fs.isOpened())
    {
        return false;
    }

    if (!fs["model_type"].isNone())
    {
        std::string sModelType;
        fs["model_type"] >> sModelType;

        if (sModelType.compare("DOUBLE_SPHERE") != 0 &&
            sModelType.compare("double_sphere") != 0 &&
            sModelType.compare("ds") != 0)
        {
            return false;
        }
    }

    m_modelType = Camera::DOUBLE_SPHERE;
    fs["camera_name"] >> m_cameraName;
    m_imageWidth = static_cast<int>(fs["image_width"]);
    m_imageHeight = static_cast<int>(fs["image_height"]);

    cv::FileNode n = fs["projection_parameters"];
    m_alpha = static_cast<double>(n["alpha"]);
    m_xi = static_cast<double>(n["xi"]);
    m_fx = static_cast<double>(n["fx"]);
    m_fy = static_cast<double>(n["fy"]);
    m_cx = static_cast<double>(n["cx"]);
    m_cy = static_cast<double>(n["cy"]);

    return true;
}

void
DoubleSphereCamera::Parameters::writeToYamlFile(const std::string& filename) const
{
    cv::FileStorage fs(filename, cv::FileStorage::WRITE);

    fs << "model_type" << "DOUBLE_SPHERE";
    fs << "camera_name" << m_cameraName;
    fs << "image_width" << m_imageWidth;
    fs << "image_height" << m_imageHeight;

    fs << "projection_parameters";
    fs << "{" << "alpha" << m_alpha
              << "xi" << m_xi
              << "fx" << m_fx
              << "fy" << m_fy
              << "cx" << m_cx
              << "cy" << m_cy << "}";

    fs.release();
}

DoubleSphereCamera::Parameters&
DoubleSphereCamera::Parameters::operator=(const Parameters& other)
{
    if (this != &other)
    {
        m_modelType = other.m_modelType;
        m_cameraName = other.m_cameraName;
        m_imageWidth = other.m_imageWidth;
        m_imageHeight = other.m_imageHeight;
        m_alpha = other.m_alpha;
        m_xi = other.m_xi;
        m_fx = other.m_fx;
        m_fy = other.m_fy;
        m_cx = other.m_cx;
        m_cy = other.m_cy;
    }
    return *this;
}

std::ostream&
operator<<(std::ostream& out, const DoubleSphereCamera::Parameters& params)
{
    out << "Camera Parameters:" << std::endl;
    out << "    model_type " << "DOUBLE_SPHERE" << std::endl;
    out << "   camera_name " << params.m_cameraName << std::endl;
    out << "   image_width " << params.m_imageWidth << std::endl;
    out << "  image_height " << params.m_imageHeight << std::endl;
    out << std::fixed << std::setprecision(10);
    out << "         alpha " << params.m_alpha << std::endl;
    out << "            xi " << params.m_xi << std::endl;
    out << "            fx " << params.m_fx << std::endl;
    out << "            fy " << params.m_fy << std::endl;
    out << "            cx " << params.m_cx << std::endl;
    out << "            cy " << params.m_cy << std::endl;
    return out;
}

// ============================================================
// DoubleSphereCamera
// ============================================================

DoubleSphereCamera::DoubleSphereCamera()
    : mParameters()
{
}

DoubleSphereCamera::DoubleSphereCamera(const Parameters& params)
    : mParameters(params)
{
}

Camera::ModelType
DoubleSphereCamera::modelType(void) const
{
    return mParameters.modelType();
}

const std::string&
DoubleSphereCamera::cameraName(void) const
{
    return mParameters.cameraName();
}

int
DoubleSphereCamera::imageWidth(void) const
{
    return mParameters.imageWidth();
}

int
DoubleSphereCamera::imageHeight(void) const
{
    return mParameters.imageHeight();
}

void
DoubleSphereCamera::estimateIntrinsics(const cv::Size& /*boardSize*/,
    const std::vector<std::vector<cv::Point3f>>& /*objectPoints*/,
    const std::vector<std::vector<cv::Point2f>>& /*imagePoints*/)
{
    // Not implemented - use kalibr for calibration
}

/**
 * \brief Lift a point from the image plane to the unit sphere (3D ray)
 *
 * DS unprojection formula:
 * Given pixel (u, v):
 * 1. mx = (u - cx) / fx, my = (v - cy) / fy
 * 2. r² = mx² + my²
 * 3. beta1 = 1 - (2*alpha - 1) * r²   (must be >= 0)
 * 4. mz = (1 - alpha² * r²) / (alpha * sqrt(beta1) + 1 - alpha)
 * 5. lambda = (mz * xi + sqrt(mz² + (1 - xi²) * r²)) / (mz² + r²)
 * 6. P = lambda * [mx, my, mz]^T - [0, 0, xi]^T (then normalize)
 */
void
DoubleSphereCamera::liftSphere(const Eigen::Vector2d& p, Eigen::Vector3d& P) const
{
    liftProjective(p, P);
}

void
DoubleSphereCamera::liftProjective(const Eigen::Vector2d& p, Eigen::Vector3d& P) const
{
    double alpha = mParameters.alpha();
    double xi = mParameters.xi();
    double fx = mParameters.fx();
    double fy = mParameters.fy();
    double cx = mParameters.cx();
    double cy = mParameters.cy();

    // Step 1: Normalize pixel coordinates
    double mx = (p(0) - cx) / fx;
    double my = (p(1) - cy) / fy;
    double r2 = mx * mx + my * my;

    // Step 2: Check validity
    double beta1 = 1.0 - (2.0 * alpha - 1.0) * r2;
    if (beta1 < 0.0)
    {
        // Point outside valid projection region, return forward direction
        P << mx, my, 1.0;
        P.normalize();
        return;
    }

    // Step 3: Compute mz
    double mz = (1.0 - alpha * alpha * r2) / (alpha * std::sqrt(beta1) + 1.0 - alpha);

    // Step 4: Compute lambda
    double mz2_plus_r2 = mz * mz + r2;
    double inner = mz * mz + (1.0 - xi * xi) * r2;
    if (inner < 0.0)
    {
        P << mx, my, 1.0;
        P.normalize();
        return;
    }

    double lambda = (mz * xi + std::sqrt(inner)) / mz2_plus_r2;

    // Step 5: Compute 3D point on unit sphere
    P(0) = lambda * mx;
    P(1) = lambda * my;
    P(2) = lambda * mz - xi;

    // Normalize to unit vector
    double norm = P.norm();
    if (norm > 1e-10)
    {
        P /= norm;
    }
}

/**
 * \brief Project a 3D point to the image plane
 *
 * DS projection formula:
 * Given 3D point P = (x, y, z):
 * 1. d1 = sqrt(x² + y² + z²)
 * 2. d2 = sqrt(x² + y² + (xi * d1 + z)²)
 * 3. denom = alpha * d2 + (1 - alpha) * (xi * d1 + z)
 * 4. u = fx * x / denom + cx
 * 5. v = fy * y / denom + cy
 */
void
DoubleSphereCamera::spaceToPlane(const Eigen::Vector3d& P, Eigen::Vector2d& p) const
{
    double alpha = mParameters.alpha();
    double xi = mParameters.xi();
    double fx = mParameters.fx();
    double fy = mParameters.fy();
    double cx = mParameters.cx();
    double cy = mParameters.cy();

    double x = P(0);
    double y = P(1);
    double z = P(2);

    double d1 = std::sqrt(x * x + y * y + z * z);
    double d2 = std::sqrt(x * x + y * y + (xi * d1 + z) * (xi * d1 + z));

    double denom = alpha * d2 + (1.0 - alpha) * (xi * d1 + z);

    if (std::fabs(denom) < 1e-10)
    {
        // Degenerate case
        p << cx, cy;
        return;
    }

    p(0) = fx * x / denom + cx;
    p(1) = fy * y / denom + cy;
}

void
DoubleSphereCamera::undistToPlane(const Eigen::Vector2d& p_u, Eigen::Vector2d& p) const
{
    // For DS model, undistorted coordinates are the same as pixel coordinates
    // (no separate distortion step)
    p = p_u;
}

cv::Mat
DoubleSphereCamera::initUndistortRectifyMap(cv::Mat& map1, cv::Mat& map2,
    float fx, float fy, cv::Size imageSize, float cx, float cy, cv::Mat rmat) const
{
    if (imageSize == cv::Size(0, 0))
    {
        imageSize = cv::Size(mParameters.imageWidth(), mParameters.imageHeight());
    }

    cv::Mat mapX = cv::Mat::zeros(imageSize.height, imageSize.width, CV_32F);
    cv::Mat mapY = cv::Mat::zeros(imageSize.height, imageSize.width, CV_32F);

    Eigen::Matrix3f R;
    cv::cv2eigen(rmat, R);

    if (fx <= 0) fx = mParameters.fx();
    if (fy <= 0) fy = mParameters.fy();
    if (cx < 0) cx = imageSize.width / 2.0f;
    if (cy < 0) cy = imageSize.height / 2.0f;

    for (int v = 0; v < imageSize.height; ++v)
    {
        for (int u = 0; u < imageSize.width; ++u)
        {
            Eigen::Vector3f xo;
            xo << (u - cx) / fx, (v - cy) / fy, 1.0f;

            Eigen::Vector3f uo = R * xo;

            Eigen::Vector2d p;
            spaceToPlane(uo.cast<double>(), p);

            mapX.at<float>(v, u) = p(0);
            mapY.at<float>(v, u) = p(1);
        }
    }

    cv::convertMaps(mapX, mapY, map1, map2, CV_32FC1, false);

    cv::Mat convergence = cv::Mat(imageSize.height, imageSize.width, CV_32F);
    return convergence;
}

int
DoubleSphereCamera::parameterCount(void) const
{
    return 6; // alpha, xi, fx, fy, cx, cy
}

const DoubleSphereCamera::Parameters&
DoubleSphereCamera::getParameters(void) const
{
    return mParameters;
}

void
DoubleSphereCamera::setParameters(const Parameters& params)
{
    mParameters = params;
}

void
DoubleSphereCamera::readParameters(const std::vector<double>& parameters)
{
    mParameters.alpha() = parameters[0];
    mParameters.xi() = parameters[1];
    mParameters.fx() = parameters[2];
    mParameters.fy() = parameters[3];
    mParameters.cx() = parameters[4];
    mParameters.cy() = parameters[5];
}

void
DoubleSphereCamera::writeParameters(std::vector<double>& parameters) const
{
    parameters.resize(6);
    parameters[0] = mParameters.alpha();
    parameters[1] = mParameters.xi();
    parameters[2] = mParameters.fx();
    parameters[3] = mParameters.fy();
    parameters[4] = mParameters.cx();
    parameters[5] = mParameters.cy();
}

void
DoubleSphereCamera::writeParametersToYamlFile(const std::string& filename) const
{
    mParameters.writeToYamlFile(filename);
}

std::string
DoubleSphereCamera::parametersToString(void) const
{
    std::ostringstream oss;
    oss << mParameters;
    return oss.str();
}

}
